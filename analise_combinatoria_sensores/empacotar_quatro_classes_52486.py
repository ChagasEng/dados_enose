"""Empacota base de quatro classes e dez divisoes LOSO por vaso."""

import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_quatro_classes_52486 import BASE, OUT


ROOT = Path(__file__).resolve().parent
PRED = ROOT / "loso_balanceado_52486_solo_binario" / "predicoes_mq_et.csv"
ARCHIVE = ROOT / "base_quatro_classes_52486.zip"
SPLIT_COLUMNS = [
    "linha_balanceada", "Coleta", "Dia", "Vaso", "Tempo", "Vaso_id",
    "MQ2", "MQ3", "MQ8", "MQ135", "MQ138",
    "Condicao_solo_binaria", "Temp_C", "Pres_kPa", "Classe_4",
]


def main() -> None:
    with BASE.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        rows = list(reader)
    assert len(rows) == 52_486
    columns = [header.index(column) for column in SPLIT_COLUMNS]
    pot_col = header.index("Vaso_id")
    id_col = header.index("linha_balanceada")
    class_col = header.index("Classe_4")

    fold_to_pot = {}
    pred_ids = set()
    with PRED.open(encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source):
            fold = int(record["fold"])
            pot = record["Vaso_id"]
            fold_to_pot.setdefault(fold, pot)
            assert fold_to_pot[fold] == pot
            row_id = record["linha_balanceada"]
            assert row_id not in pred_ids
            pred_ids.add(row_id)
            assert rows[int(row_id)][pot_col] == pot
    assert pred_ids == {row[id_col] for row in rows}
    assert set(fold_to_pot) == set(range(1, 11))
    assert len(set(fold_to_pot.values())) == 10

    readme = """BASE DE QUATRO CLASSES: 52.486 LEITURAS, 31 COLETAS, DEZ VASOS

Classe_4 = 0: saudavel seco; 1: saudavel molhado;
           2: infectado seco; 3: infectado molhado.
Os nomes saudavel/infectado indicam os grupos experimentais controle/inoculado.
Eles nao substituem confirmacao nematologica individual.

Conversao da base anterior:
Classe_binaria_original=1 e Condicao_solo_binaria=1 -> Classe_4=0.
Classe_binaria_original=1 e Condicao_solo_binaria=0 -> Classe_4=1.
Classe_binaria_original=0 e Condicao_solo_binaria=1 -> Classe_4=2.
Classe_binaria_original=0 e Condicao_solo_binaria=0 -> Classe_4=3.
Condicao_solo_binaria 1=seco, 0=molhado. A regra foi preservada.

base_4classes_52486.csv: base completa, com a classe antiga renomeada para
Classe_binaria_original, alvo novo Classe_4 e rotulo legivel Rotulo_4.
treino/ e teste/: dez rodadas LOSO. Um vaso em teste e nove em treino;
NAO e divisao 70/30. Nenhuma leitura, coleta ou vaso aparece nos dois
conjuntos da mesma rodada. Os .txt sao CSV em UTF-8.
teste/teste_consolidado_loso_52486.txt: reune uma unica vez as leituras
de teste das dez rodadas, com a coluna fold. Este arquivo tem as quatro
classes e foi a unidade de reuniao das previsoes para calcular metricas.
resumo_dos_folds.csv: mostra quantas leituras de cada classe ha em cada
arquivo de teste. Um vaso saudavel tem apenas classes 0 e 1; um vaso
inoculado tem apenas 2 e 3. Por isso, cada teste individual LOSO possui
duas classes, mas o teste consolidado possui as quatro.
NAO houve uma particao separada chamada validacao no calculo destes
resultados. Uma validacao em que cada parte tenha as quatro classes
exigiria outro desenho de divisao por vasos e novos treinamentos.

As pastas treino/teste contêm apenas identificadores, as oito variaveis
da configuracao principal e Classe_4. Os identificadores nao devem ser
usados como entradas. A classe binaria original e Rotulo_4 foram retirados
das pastas treino/teste para evitar vazamento acidental. A entrada
Condicao_solo_binaria revela diretamente se a classe e seca ou molhada;
por isso, acuracia de quatro classes com essa entrada nao mede isoladamente
a deteccao de inoculacao. Compare tambem o acerto controle/inoculado.

Cada vaso aparece nas duas condicoes do solo; portanto, nao existe uma
unica classe de quatro estados para um vaso inteiro. Para classificar o
grupo do vaso, agregue as probabilidades de classes 0+1 (controle) ou
2+3 (inoculado), mantendo a distincao entre vaso e condicao do solo.

Este conjunto de 52.486 ja havia sido balanceado antes do LOSO, e cinco
coletas haviam sido removidas com criterios que incluiram erros de modelo.
As analises seguem exploratorias.
"""

    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(BASE, "base_4classes_52486.csv")
        archive.write(OUT / "contagem_quatro_classes.csv", "contagem_quatro_classes.csv")
        archive.writestr("LEIA-ME.txt", readme)
        for fold in range(1, 11):
            held_out = fold_to_pot[fold]
            for part in ("treino", "teste"):
                name = f"{part}/rodada_{fold:02d}_teste_{held_out}.txt"
                count = 0
                with archive.open(name, "w") as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                        writer = csv.writer(target)
                        writer.writerow(SPLIT_COLUMNS)
                        for row in rows:
                            if (row[pot_col] == held_out) == (part == "teste"):
                                assert row[class_col] in {"0", "1", "2", "3"}
                                writer.writerow([row[index] for index in columns])
                                count += 1
                if part == "teste":
                    assert count == sum(row[pot_col] == held_out for row in rows)
            print(f"Rodada {fold:02d}: teste={held_out}", flush=True)
        fold_for_pot = {pot: fold for fold, pot in fold_to_pot.items()}
        consolidated_name = "teste/teste_consolidado_loso_52486.txt"
        with archive.open(consolidated_name, "w") as binary:
            with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["fold", *SPLIT_COLUMNS])
                for row in rows:
                    writer.writerow([fold_for_pot[row[pot_col]],
                                     *[row[index] for index in columns]])
        summary = io.StringIO(newline="")
        writer = csv.writer(summary)
        writer.writerow(["fold", "vaso_em_teste", "n_treino", "n_teste",
                         "teste_classe_0", "teste_classe_1", "teste_classe_2",
                         "teste_classe_3"])
        for fold in range(1, 11):
            held_out = fold_to_pot[fold]
            counts = Counter(int(row[class_col]) for row in rows if row[pot_col] == held_out)
            n_test = sum(counts.values())
            writer.writerow([fold, held_out, 52_486 - n_test, n_test,
                             *[counts[label] for label in range(4)]])
        archive.writestr("resumo_dos_folds.csv", summary.getvalue())
    with ZipFile(ARCHIVE) as archive:
        assert len(archive.namelist()) == 25
        assert archive.testzip() is None
    print("ZIP:", ARCHIVE, "bytes:", ARCHIVE.stat().st_size)


if __name__ == "__main__":
    main()
