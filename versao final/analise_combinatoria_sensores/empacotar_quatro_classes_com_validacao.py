"""Cria cinco divisoes por vasos com quatro classes em treino/validacao/teste."""

import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_quatro_classes_52486 import BASE


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "base_quatro_classes_treino_validacao_teste_52486.zip"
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
    pot_col = header.index("Vaso_id")
    group_col = header.index("Classe_binaria_original")
    class_col = header.index("Classe_4")
    selected = [header.index(name) for name in SPLIT_COLUMNS]
    infected = sorted({row[pot_col] for row in rows if row[group_col] == "0"})
    healthy = sorted({row[pot_col] for row in rows if row[group_col] == "1"})
    assert len(infected) == len(healthy) == 5

    readme = """DIVISOES ALTERNATIVAS: QUATRO CLASSES EM CADA PARTE

Cada uma das cinco rodadas coloca um vaso controle e um vaso inoculado
em TESTE, outro par em VALIDACAO, e os seis vasos restantes em TREINO.
Assim, treino, validacao e teste de cada rodada contem as classes
0=saudavel seco, 1=saudavel molhado, 2=infectado seco,
3=infectado molhado. Nenhum vaso ou coleta aparece em duas partes da
mesma rodada. Cada vaso passa uma vez por teste e uma por validacao.

NAO e divisao LOSO nem 70/30. Sao aproximadamente 6/2/2 vasos por
rodada, com quantidades de leituras diferentes por vaso. Estes arquivos
NAO produziram a tabela LOSO publicada anteriormente. Para usar este
novo protocolo, e necessario retreinar todos os modelos e recalcular
as metricas. O ZIP base_quatro_classes_52486.zip continua sendo o que
reproduz a tabela LOSO anterior.

Os .txt sao CSV com cabecalho e codificacao UTF-8. Os identificadores
nao devem ser usados como entradas. O solo binario revela diretamente
a componente seca/molhada da classe quando usado como entrada.
"""
    map_buffer = io.StringIO(newline="")
    map_writer = csv.writer(map_buffer)
    map_writer.writerow(["rodada", "parte", "vasos", "n_vasos", "n_leituras",
                         "classe_0", "classe_1", "classe_2", "classe_3"])
    test_pots_seen = set()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(BASE, "base_4classes_52486.csv")
        archive.writestr("LEIA-ME.txt", readme)
        for index in range(5):
            test_pots = {infected[index], healthy[index]}
            validation_pots = {infected[(index + 1) % 5], healthy[(index + 1) % 5]}
            train_pots = set(infected + healthy) - test_pots - validation_pots
            assert len(train_pots) == 6
            assert not (test_pots & validation_pots)
            assert not (test_pots & train_pots)
            assert not (validation_pots & train_pots)
            test_pots_seen.update(test_pots)
            for part, pots in (("treino", train_pots),
                               ("validacao", validation_pots),
                               ("teste", test_pots)):
                selected_rows = [row for row in rows if row[pot_col] in pots]
                counts = Counter(int(row[class_col]) for row in selected_rows)
                assert set(counts) == {0, 1, 2, 3}
                name = f"{part}/rodada_{index + 1:02d}.txt"
                with archive.open(name, "w") as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                        writer = csv.writer(target)
                        writer.writerow(SPLIT_COLUMNS)
                        writer.writerows([row[column] for column in selected]
                                         for row in selected_rows)
                map_writer.writerow([index + 1, part, ";".join(sorted(pots)), len(pots),
                                     len(selected_rows), *[counts[label] for label in range(4)]])
            print("Rodada", index + 1, "teste", sorted(test_pots),
                  "validacao", sorted(validation_pots), flush=True)
        archive.writestr("mapa_das_divisoes.csv", map_buffer.getvalue())
    assert test_pots_seen == set(infected + healthy)
    with ZipFile(ARCHIVE) as archive:
        assert len(archive.namelist()) == 18
        assert archive.testzip() is None
    print("ZIP:", ARCHIVE, "bytes:", ARCHIVE.stat().st_size)


if __name__ == "__main__":
    main()
