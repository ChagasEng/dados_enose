"""Empacota 12 arquivos: uma classe por arquivo em treino/validacao/teste."""

import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_quatro_classes_52486 import BASE


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "base_4classes_separadas_treino_validacao_teste_52486.zip"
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
    group_col = header.index("Classe_binaria_original")
    class_col = header.index("Classe_4")
    id_col = header.index("linha_balanceada")

    infected = sorted({row[pot_col] for row in rows if row[group_col] == "0"})
    healthy = sorted({row[pot_col] for row in rows if row[group_col] == "1"})
    assert len(infected) == len(healthy) == 5

    # Um vaso de cada grupo em teste; outro par em validacao; seis em treino.
    sets = {
        "teste": {infected[0], healthy[0]},
        "validacao": {infected[1], healthy[1]},
    }
    sets["treino"] = set(infected + healthy) - sets["teste"] - sets["validacao"]
    assert len(sets["treino"]) == 6
    assert not (sets["treino"] & sets["validacao"])
    assert not (sets["treino"] & sets["teste"])
    assert not (sets["validacao"] & sets["teste"])

    readme = """ARQUIVOS INDIVIDUAIS DAS QUATRO CLASSES

Estrutura:
treino/classe_0.txt, treino/classe_1.txt, treino/classe_2.txt,
treino/classe_3.txt; e o mesmo em validacao/ e teste/.
Cada arquivo contem SOMENTE linhas da classe indicada no nome.
Todos sao tabelas CSV com extensao .txt, virgula, cabecalho e UTF-8.

Classe 0 = saudavel seco; 1 = saudavel molhado;
2 = infectado seco; 3 = infectado molhado.
Os nomes saudavel/infectado representam controle/inoculado experimental.

Divisao por VASO: seis vasos em treino, dois em validacao e dois em teste.
Cada uma das tres partes tem um ou mais vasos de ambos os grupos
experimentais e, por isso, as quatro classes. Cada uma das 52.486
leituras aparece em exatamente um arquivo. Nenhum vaso nem coleta
atravessa duas partes. Os identificadores nao sao entradas do modelo.

ESTA DIVISAO NAO E A VALIDACAO LOSO QUE GEROU A TABELA ANTERIOR.
As metricas da tabela anterior nao podem ser atribuidas a estes arquivos.
Para resultados desta divisao, os modelos precisam ser treinados novamente.
"""
    manifest = io.StringIO(newline="")
    manifest_writer = csv.writer(manifest)
    manifest_writer.writerow(["parte", "classe_4", "vasos", "n_vasos", "n_leituras"])
    exported_ids = set()
    with ZipFile(OUT, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("LEIA-ME.txt", readme)
        for part in ("treino", "validacao", "teste"):
            pots = sets[part]
            for class_id in range(4):
                chosen = [row for row in rows if row[pot_col] in pots and
                          int(row[class_col]) == class_id]
                assert chosen
                for row in chosen:
                    assert row[id_col] not in exported_ids
                    exported_ids.add(row[id_col])
                    assert int(row[class_col]) == class_id
                name = f"{part}/classe_{class_id}.txt"
                with archive.open(name, "w") as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8", newline="") as target:
                        writer = csv.writer(target)
                        writer.writerow(COLUMNS)
                        writer.writerows([row[index] for index in selected] for row in chosen)
                manifest_writer.writerow([part, class_id, ";".join(sorted(pots)),
                                          len(pots), len(chosen)])
                print(name, len(chosen), flush=True)
        archive.writestr("mapa_e_contagens.csv", manifest.getvalue())
    assert exported_ids == {row[id_col] for row in rows}
    with ZipFile(OUT) as archive:
        assert len(archive.namelist()) == 14
        assert archive.testzip() is None
    print("ZIP:", OUT, "bytes:", OUT.stat().st_size)


if __name__ == "__main__":
    main()
