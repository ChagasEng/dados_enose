"""Empacota os dados de treino e teste das dez rodadas LOSO da tabela."""

import csv
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "loso_balanceado_52486_solo_binario"
BASE = DATA / "base_balanceada.csv"
PRED = DATA / "predicoes_mq_et.csv"
OUT = ROOT / "treino_teste_tabela_52486.zip"
COLUMNS = [
    "linha_balanceada", "Coleta", "Dia", "Vaso", "Tempo", "Vaso_id", "Classe",
    "MQ2", "MQ3", "MQ8", "MQ135", "MQ138", "Condicao_solo_binaria",
    "Temp_C", "Pres_kPa",
]


def main():
    with BASE.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        rows = list(reader)

    assert len(rows) == 52_486
    id_col = header.index("linha_balanceada")
    pot_col = header.index("Vaso_id")
    collection_col = header.index("Coleta")
    selected_columns = [header.index(column) for column in COLUMNS]
    assert {row[id_col] for row in rows} == {str(i) for i in range(52_486)}

    fold_to_pots = {}
    predicted_ids = set()
    with PRED.open(encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source):
            fold = int(record["fold"])
            fold_to_pots.setdefault(fold, set()).add(record["Vaso_id"])
            row_id = record["linha_balanceada"]
            assert row_id not in predicted_ids, row_id
            predicted_ids.add(row_id)
            assert rows[int(row_id)][pot_col] == record["Vaso_id"]

    assert predicted_ids == {row[id_col] for row in rows}
    assert set(fold_to_pots) == set(range(1, 11))
    assert all(len(pots) == 1 for pots in fold_to_pots.values())
    assert len({next(iter(pots)) for pots in fold_to_pots.values()}) == 10

    readme = """DADOS DE TREINO E TESTE DA TABELA DE 52.486 LEITURAS

1. QUAL FOI A DIVISAO?

NAO houve divisao 70/30. A tabela foi gerada por validacao LOSO
(Leave-One-Subject-Out), com dez rodadas. Em cada rodada, um vaso inteiro
ficou em teste e os outros nove ficaram em treino. Todos os classificadores
e cenarios usaram exatamente as mesmas dez divisoes. O classificador foi
treinado novamente do zero a cada rodada. Treino e teste da mesma rodada
nao compartilham leituras, coletas nem vasos.

Como os vasos tem quantidades diferentes de leituras, o percentual de
leituras em treino/teste muda entre rodadas; nao corresponde a 90/10
exatos em leituras. Cada uma das 52.486 leituras aparece uma vez em teste
e nove vezes em treino, em rodadas diferentes. As metricas por leitura
reunem as previsoes dos dez testes, cada leitura contada uma unica vez.

Rodada | Vaso em teste      | Leituras treino | Leituras teste
"""
    for fold in range(1, 11):
        held_out = next(iter(fold_to_pots[fold]))
        n_test = sum(row[pot_col] == held_out for row in rows)
        readme += f"{fold:02d}     | {held_out:<18} | {52_486 - n_test:>14} | {n_test:>14}\n"
    readme += """
2. O QUE EXISTE NO ZIP?

treino/rodada_XX_teste_VASO.txt: leituras dos outros nove vasos.
teste/rodada_XX_teste_VASO.txt: leituras do vaso reservado.
Os .txt sao tabelas CSV (virgula, cabecalho, codificacao UTF-8).
Os arquivos contem apenas as oito variaveis que aparecem nos cenarios
da tabela, mais identificadores e Classe. A coluna Conjunto da antiga
particao de treino/teste foi removida: ela NAO foi usada nesta analise.
Classe e identificadores nao foram oferecidos ao classificador como entradas.

3. COMO CADA CLASSIFICADOR FOI EXECUTADO?

Em cada rodada, os modelos receberam apenas as leituras representadas no
arquivo de treino daquela rodada para ajustar seus parametros. As leituras
representadas no arquivo de teste foram usadas para gerar previsoes e
comparar com a Classe verdadeira. Os arquivos do ZIP foram exportados da
mesma base usada pelo script, apos a execucao. Os cenarios:

* MQ: MQ2, MQ3, MQ8, MQ135, MQ138.
* MQ + ambiente: os cinco MQ + Condicao_solo_binaria, Temp_C e Pres_kPa.
* Ambiente: apenas Condicao_solo_binaria, Temp_C e Pres_kPa (somente ET).

ET (Extra Trees): 900 arvores, max_features=sqrt, min_samples_leaf=10,
bootstrap=False, semente 42. Ajustado no treino, aplicado ao teste.
RF (Random Forest): 300 arvores, class_weight=balanced, semente 42.
MLP: rede 64/32, StandardScaler ajustado somente no treino; usa 15% do
proprio treino para parada antecipada (isso NAO e um teste 70/30).
k-NN: cinco vizinhos, pesos por distancia, StandardScaler ajustado somente
no treino.
TCN: StandardScaler ajustado somente no treino; janelas de 128 leituras,
passo 64, construidas separadamente por coleta; 60 epocas, lote de 32.
As probabilidades das janelas que cobrem cada leitura do teste sao
promediadas para produzir uma previsao por leitura.
Ensemble: media simples das probabilidades de ET, RF, TCN, MLP e k-NN,
calculadas sobre os mesmos testes. Nao e um classificador treinado a parte.

Todos atribuem classe 1 quando P(classe 1) >= 0,5; caso contrario,
atribuem classe 0. Classe 0 = inoculado; classe 1 = controle.

4. LIMITE METODOLOGICO

Estes arquivos reproduzem as divisoes da tabela, sem corrigir suas etapas
anteriores. O balanceamento para 26.243 leituras por classe foi feito antes
das dez divisoes. Cinco coletas foram excluidas antes disso; quatro delas
incluem no registro de exclusao o motivo "erro_concentrado_loso_original".
A selecao de entradas/modelos usou os mesmos dez vasos. Por isso, a tabela
deve ser tratada como exploratoria e nao como validacao independente.
"""
    counts = {}
    with ZipFile(OUT, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr("LEIA-ME.txt", readme)
        for fold in range(1, 11):
            held_out = next(iter(fold_to_pots[fold]))
            test_collections = {row[collection_col] for row in rows if row[pot_col] == held_out}
            train_collections = {row[collection_col] for row in rows if row[pot_col] != held_out}
            assert not (test_collections & train_collections)
            counts[fold] = {}
            for part in ("treino", "teste"):
                name = f"{part}/rodada_{fold:02d}_teste_{held_out}.txt"
                count = 0
                with archive.open(name, "w") as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                        writer = csv.writer(target)
                        writer.writerow(COLUMNS)
                        for row in rows:
                            is_test = row[pot_col] == held_out
                            if is_test == (part == "teste"):
                                writer.writerow([row[index] for index in selected_columns])
                                count += 1
                counts[fold][part] = count
            assert counts[fold]["treino"] + counts[fold]["teste"] == 52_486

    assert sum(item["teste"] for item in counts.values()) == 52_486
    with ZipFile(OUT) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == 21
    print(f"ZIP: {OUT}")
    print(f"Tamanho: {OUT.stat().st_size:,} bytes")
    for fold, item in counts.items():
        print(f"Rodada {fold:02d}: treino={item['treino']:,}, teste={item['teste']:,}")


if __name__ == "__main__":
    main()
