"""Cria uma base limpa de quatro classes a partir das 52.486 leituras."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loso_balanceado_52486_solo_binario" / "base_balanceada.csv"
OUT = ROOT / "quatro_classes_52486"
BASE = OUT / "base_4classes_52486.csv"

LABELS = {
    0: "saudavel_seco",
    1: "saudavel_molhado",
    2: "infectado_seco",
    3: "infectado_molhado",
}

FEATURES_MQ = ["MQ2", "MQ3", "MQ8", "MQ135", "MQ138"]
FEATURES_ENV = ["Condicao_solo_binaria", "Temp_C", "Pres_kPa"]
COLUMNS = [
    "linha_balanceada", "Coleta", "Dia", "Vaso", "Tempo", "Vaso_id",
    "Classe_binaria_original", "Condicao_solo_binaria", "Soil_indice_0_1",
    "Temp_C", "Pres_kPa", *FEATURES_MQ, "Classe_4", "Rotulo_4",
]


def prepare() -> pd.DataFrame:
    original = pd.read_csv(SOURCE)
    assert len(original) == 52_486
    assert original.Classe.value_counts().to_dict() == {0: 26_243, 1: 26_243}
    assert set(original.Condicao_solo_binaria.unique()) == {0, 1}
    assert original.Vaso_id.nunique() == 10 and original.Coleta.nunique() == 31
    assert original.linha_balanceada.equals(pd.Series(np.arange(len(original))))

    data = original.rename(columns={"Classe": "Classe_binaria_original"}).copy()
    # Original: 0=inoculado, 1=controle. Solo: 1=seco, 0=molhado.
    data["Classe_4"] = (
        2 * data.Classe_binaria_original.eq(0).astype(np.int8)
        + data.Condicao_solo_binaria.eq(0).astype(np.int8)
    )
    data["Rotulo_4"] = data.Classe_4.map(LABELS)
    data = data[COLUMNS]
    assert not data.isna().any().any()
    assert data.groupby("Vaso_id").Classe_binaria_original.nunique().eq(1).all()
    assert data.Classe_4.value_counts().sort_index().to_dict() == {
        0: 16_516, 1: 9_727, 2: 15_081, 3: 11_162,
    }

    OUT.mkdir(exist_ok=True)
    data.to_csv(BASE, index=False)
    summary = (data.groupby(["Classe_4", "Rotulo_4"], as_index=False)
               .agg(leituras=("Classe_4", "size"),
                    vasos=("Vaso_id", "nunique"),
                    coletas_com_alguma_leitura=("Coleta", "nunique")))
    summary.to_csv(OUT / "contagem_quatro_classes.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print("Base:", BASE, flush=True)
    return data


if __name__ == "__main__":
    prepare()
