"""Localiza as leituras rejeitadas pelo limiar de 70% no LOSO ponderado.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/diagnosticar_indeterminadas_loso.py
Usa previsoes ja existentes; nao treina modelos.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rodar_loso_55946_ponderado import load_data


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "loso_55946_ponderado_solo_binario"
OUT = PREDICTIONS / "rejeicao_limiar_070" / "grupos_indeterminados"
SCENARIOS = ("mq", "mq_ambiente")
MODELS = ("et", "rf", "tcn", "mlp", "knn", "ensemble")
THRESHOLD = 0.70
MQ = ("MQ2", "MQ3", "MQ8", "MQ135", "MQ138")


def group_summary(data: pd.DataFrame, columns: list[str], scenario: str,
                  model: str) -> pd.DataFrame:
    summary = (data.groupby(columns, dropna=False, as_index=False)
               .agg(leituras=("indeterminada", "size"),
                    indeterminadas=("indeterminada", "sum")))
    summary["taxa_indeterminada"] = summary.indeterminadas / summary.leituras
    summary["fracao_das_indeterminadas_do_modelo"] = (
        summary.indeterminadas / int(data.indeterminada.sum())
    )
    summary.insert(0, "modelo", model)
    summary.insert(0, "cenario", scenario)
    return summary


def main() -> None:
    data = load_data()
    assert data.linha_filtrada.equals(pd.Series(np.arange(len(data))))
    data["grupo_experimental"] = data.Classe.map({0: "inoculado", 1: "controle"})
    data["solo"] = data.Condicao_solo_binaria.map({0: "molhado", 1: "seco"})
    detail_columns = [
        "linha_filtrada", "Coleta", "Dia", "Vaso_id", "Classe",
        "grupo_experimental", "solo", "Tempo", "Soil_indice_0_1",
        "Temp_C", "Pres_kPa", *MQ,
    ]
    summaries = {"classe_solo": [], "vaso": [], "coleta": []}
    details = []
    rejection_counts = {scenario: np.zeros(len(data), dtype=np.int8)
                        for scenario in SCENARIOS}

    for scenario in SCENARIOS:
        for model in MODELS:
            predictions = pd.read_csv(PREDICTIONS / f"predicoes_{scenario}_{model}.csv")
            assert len(predictions) == len(data)
            assert predictions.linha_filtrada.equals(data.linha_filtrada)
            assert predictions.Classe.equals(data.Classe)
            assert predictions.Vaso_id.equals(data.Vaso_id)
            p1 = predictions.probabilidade_classe_1.to_numpy(dtype=float)
            assert np.isfinite(p1).all() and ((0 <= p1) & (p1 <= 1)).all()
            rejected = np.maximum(p1, 1 - p1) < THRESHOLD
            rejection_counts[scenario] += rejected.astype(np.int8)

            current = data[detail_columns].copy()
            current["indeterminada"] = rejected
            for key, cols in {
                "classe_solo": ["Classe", "grupo_experimental", "solo"],
                "vaso": ["Classe", "grupo_experimental", "Vaso_id"],
                "coleta": ["Classe", "grupo_experimental", "solo", "Coleta", "Vaso_id"],
            }.items():
                summaries[key].append(group_summary(current, cols, scenario, model))

            selected = current.loc[rejected, detail_columns].copy()
            selected.insert(0, "modelo", model)
            selected.insert(0, "cenario", scenario)
            selected["probabilidade_classe_0"] = 1 - p1[rejected]
            selected["probabilidade_classe_1"] = p1[rejected]
            details.append(selected)

    OUT.mkdir(parents=True, exist_ok=True)
    for key, parts in summaries.items():
        report = pd.concat(parts, ignore_index=True)
        report.to_csv(OUT / f"resumo_por_{key}.csv", index=False)
    all_details = pd.concat(details, ignore_index=True)
    all_details.to_csv(OUT / "leituras_indeterminadas_todos_modelos.csv", index=False)

    overlap = data[detail_columns].copy()
    for scenario in SCENARIOS:
        overlap[f"n_modelos_indeterminados_{scenario}"] = rejection_counts[scenario]
    overlap.to_csv(OUT / "concordancia_por_leitura.csv", index=False)

    expected = pd.read_csv(PREDICTIONS / "rejeicao_limiar_070" /
                           "resumo_classificadores.csv")
    observed = (all_details.groupby(["cenario", "modelo"], as_index=False)
                .size().rename(columns={"size": "indeterminadas"}))
    check = expected.merge(observed, on=["cenario", "modelo"],
                           suffixes=("_esperadas", "_observadas"), validate="one_to_one")
    assert len(check) == 12
    assert (check.indeterminadas_esperadas == check.indeterminadas_observadas).all()

    (OUT / "LEIA-ME.txt").write_text(
        """DIAGNOSTICO DAS LEITURAS INDETERMINADAS NO LOSO PONDERADO

Base: 55.946 leituras, 31 coletas e 10 vasos. Classe real 0 = grupo
inoculado; classe real 1 = grupo controle. Solo: 1 = seco, 0 = molhado.
O grupo inoculado e definido pelo experimento, nao por confirmacao
nematologica individual. Em cada modelo/cenario, uma leitura fica
indeterminada quando max(P(0), P(1)) < 0,70.

resumo_por_classe_solo.csv: quantidades e taxas por classe real e solo.
resumo_por_vaso.csv: quantidades e taxas por vaso biologico.
resumo_por_coleta.csv: quantidades e taxas por coleta e condicao do solo.
leituras_indeterminadas_todos_modelos.csv: uma linha para cada combinacao
modelo/cenario/leitura rejeitada, incluindo sinais e probabilidades.
concordancia_por_leitura.csv: numero de modelos (0 a 6) que rejeitou cada
leitura nos cenarios so MQ e MQ + ambiente.

Taxa = indeterminadas / leituras do proprio grupo. Fracao = parcela de
todas as indeterminadas daquele modelo/cenario que pertence ao grupo.
Leituras de uma mesma coleta e vaso sao correlacionadas. Este diagnostico
e descritivo; o limiar foi aplicado apos a avaliacao LOSO e as
probabilidades nao foram calibradas. 'Indeterminada' nao quer dizer que
o vaso nao pertence a nenhum dos dois grupos experimentais.
""",
        encoding="utf-8",
    )
    print("Registros modelo/cenario/leitura indeterminada:", len(all_details))
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
