"""Empacota as divisoes LOSO originais em arquivos separados por classe."""

import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_quatro_classes_52486 import BASE


ROOT = Path(__file__).resolve().parent
PRED = ROOT / "quatro_classes_52486" / "resultados_et_loso" / "predicoes_mq_ambiente.csv"
OUT = ROOT / "base_4classes_LOSO_por_classe_52486.zip"
COLUMNS = [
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
    selected = [header.index(column) for column in COLUMNS]
    pot_col = header.index("Vaso_id")
    class_col = header.index("Classe_4")
    id_col = header.index("linha_balanceada")
    fold_to_pot = {}
    row_to_fold = {}
    with PRED.open(encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source):
            fold = int(record["fold"])
            pot = record["Vaso_id"]
            row_id = record["linha_balanceada"]
            fold_to_pot.setdefault(fold, pot)
            assert fold_to_pot[fold] == pot
            assert row_id not in row_to_fold
            row_to_fold[row_id] = fold
            assert rows[int(row_id)][pot_col] == pot
            assert rows[int(row_id)][class_col] == record["Classe_4"]
    assert len(row_to_fold) == 52_486
    assert set(fold_to_pot) == set(range(1, 11))
    assert len(set(fold_to_pot.values())) == 10

    readme = """COMO LER ESTE ZIP: QUATRO CLASSES EM DEZ RODADAS LOSO

CLASSES
0 = saudavel seco      (16.516 leituras diferentes)
1 = saudavel molhado   ( 9.727 leituras diferentes)
2 = infectado seco     (15.081 leituras diferentes)
3 = infectado molhado  (11.162 leituras diferentes)
TOTAL: 52.486 leituras diferentes. Saudavel/infectado sao os nomes dos
grupos experimentais controle/inoculado.

ARQUIVOS
treino/classe_0.txt ... treino/classe_3.txt
teste/classe_0.txt  ... teste/classe_3.txt
Cada arquivo tem somente a classe indicada no nome. Os arquivos .txt
sao tabelas CSV (virgulas, cabecalho, UTF-8). A coluna fold significa
RODADA e vai de 1 a 10. Para ver apenas uma rodada, filtre fold pelo
mesmo numero em TODOS os arquivos de treino e teste.
Nao treine juntando os dez folds de treino de uma vez: isso misturaria
rodadas e colocaria no treino leituras usadas como teste em outro fold.

EXEMPLO CONCRETO
Na rodada 1, o vaso inoculado classe_0_vaso_1 foi para teste. As
leituras desse vaso aparecem em teste/classe_2.txt e classe_3.txt com
fold=1. Os outros nove vasos aparecem nos arquivos treino/ com fold=1.
Na rodada 6, um vaso controle foi para teste: por isso, seu teste tem
somente classes 0 e 1. Juntando as dez rodadas de teste, aparecem as
quatro classes. Cada leitura foi testada exatamente UMA vez.

POR QUE HA MAIS LINHAS NOS ARQUIVOS DE TREINO?
Cada leitura entra no treino de nove rodadas diferentes e no teste de
uma rodada. Ela NAO e repetida dentro da mesma rodada. Ao juntar as
dez rodadas, os arquivos treino/ tem 472.374 linhas (52.486 x 9).
Isso nao significa que existam 472.374 leituras diferentes.
As linhas de treino por classe, somando as dez rodadas, sao:
classe 0: 148.644; classe 1: 87.543;
classe 2: 135.729; classe 3: 100.458.
Os arquivos teste/ tem 52.486 linhas no total, sem repeticao.

O QUE FOI VALIDADO?
LOSO = treinar com nove vasos e testar no decimo; repetir dez vezes.
Treino e teste da MESMA rodada nao compartilham vaso nem leitura.
Nao existe uma terceira pasta de validacao neste resultado: o teste
por vaso e a avaliacao LOSO. A MLP separa parte do proprio treino
apenas para decidir quando parar o ajuste; isso nao cria outro teste.
mapa_dos_folds.csv mostra o vaso de teste e as contagens de cada rodada.

ENTRADAS DO MODELO
Os identificadores e Classe_4 nao sao entradas. A configuracao
principal usa MQ2, MQ3, MQ8, MQ135, MQ138, Condicao_solo_binaria,
Temp_C e Pres_kPa. A outra usa apenas os cinco MQ. O solo binario
informa diretamente se a classe e seca ou molhada.
"""

    file_counts = Counter()
    with ZipFile(OUT, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("LEIA-ME.txt", readme)
        for part in ("treino", "teste"):
            for label in range(4):
                name = f"{part}/classe_{label}.txt"
                with archive.open(name, "w") as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                        writer = csv.writer(target)
                        writer.writerow(["fold", *COLUMNS])
                        for fold in range(1, 11):
                            held_out = fold_to_pot[fold]
                            for row in rows:
                                if int(row[class_col]) != label:
                                    continue
                                is_test = row[pot_col] == held_out
                                if is_test == (part == "teste"):
                                    if is_test:
                                        assert row_to_fold[row[id_col]] == fold
                                    else:
                                        assert row_to_fold[row[id_col]] != fold
                                    writer.writerow([fold, *[row[index] for index in selected]])
                                    file_counts[part, fold, label] += 1
                print(name, sum(file_counts[part, fold, label] for fold in range(1, 11)), flush=True)
        manifest = io.StringIO(newline="")
        writer = csv.writer(manifest)
        writer.writerow(["fold", "vaso_em_teste", "parte", "classe_0", "classe_1",
                         "classe_2", "classe_3", "total"])
        for fold in range(1, 11):
            for part in ("treino", "teste"):
                counts = [file_counts[part, fold, label] for label in range(4)]
                assert sum(counts) == 52_486 - sum(
                    file_counts["teste", fold, label] for label in range(4)
                ) if part == "treino" else sum(counts) > 0
                writer.writerow([fold, fold_to_pot[fold], part, *counts, sum(counts)])
        archive.writestr("mapa_dos_folds.csv", manifest.getvalue())

    assert sum(file_counts["teste", fold, label]
               for fold in range(1, 11) for label in range(4)) == 52_486
    assert sum(file_counts["treino", fold, label]
               for fold in range(1, 11) for label in range(4)) == 52_486 * 9
    with ZipFile(OUT) as archive:
        assert len(archive.namelist()) == 10
        assert archive.testzip() is None
    print("ZIP:", OUT, "bytes:", OUT.stat().st_size)


if __name__ == "__main__":
    main()
