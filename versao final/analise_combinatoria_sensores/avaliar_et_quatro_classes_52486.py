"""Avalia Extra Trees em quatro classes por LOSO na base de 52.486."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import LeaveOneGroupOut

from preparar_quatro_classes_52486 import (
    BASE, FEATURES_ENV, FEATURES_MQ, LABELS, OUT,
)
from rodar_combinacoes import model as extra_trees_model


SCENARIOS = {
    "mq": FEATURES_MQ,
    "mq_temp_pres": [*FEATURES_MQ, "Temp_C", "Pres_kPa"],
    "mq_ambiente": [*FEATURES_MQ, *FEATURES_ENV],
    "ambiente": FEATURES_ENV,
}
RESULTS = OUT / "resultados_et_loso"


def evaluate(data: pd.DataFrame, name: str, features: list[str]) -> pd.DataFrame:
    path = RESULTS / f"predicoes_{name}.csv"
    if path.exists():
        pred = pd.read_csv(path)
        assert pred.linha_balanceada.equals(data.linha_balanceada)
        assert pred.Classe_4.equals(data.Classe_4)
        return pred

    parts = []
    folds = LeaveOneGroupOut().split(data[features], data.Classe_4, data.Vaso_id)
    for fold, (train_idx, test_idx) in enumerate(folds, 1):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        assert train.Vaso_id.nunique() == 9 and test.Vaso_id.nunique() == 1
        assert not (set(train.Vaso_id) & set(test.Vaso_id))
        assert not (set(train.Coleta) & set(test.Coleta))
        fitted = extra_trees_model().set_params(n_jobs=6).fit(train[features], train.Classe_4)
        assert list(fitted.classes_) == [0, 1, 2, 3]
        probabilities = fitted.predict_proba(test[features])
        part = test[["linha_balanceada", "Coleta", "Dia", "Vaso_id",
                     "Classe_binaria_original", "Condicao_solo_binaria", "Classe_4"]].copy()
        part["fold"] = fold
        for label in range(4):
            part[f"prob_classe_{label}"] = probabilities[:, label]
        part["predicao_4"] = probabilities.argmax(axis=1)
        parts.append(part)
        print(f"{name}: rodada {fold}/10", flush=True)
    pred = pd.concat(parts).sort_values("linha_balanceada").reset_index(drop=True)
    assert len(pred) == 52_486 and pred.linha_balanceada.equals(data.linha_balanceada)
    pred.to_csv(path, index=False)
    return pred


def summarize(pred: pd.DataFrame, scenario: str) -> dict:
    y, yhat = pred.Classe_4, pred.predicao_4
    probabilities = pred[[f"prob_classe_{i}" for i in range(4)]].to_numpy()
    actual_inoculated = pred.Classe_binaria_original.eq(0).to_numpy()
    predicted_inoculated = np.isin(yhat, [2, 3])
    actual_wet = pred.Condicao_solo_binaria.eq(0).to_numpy()
    predicted_wet = np.isin(yhat, [1, 3])
    precision, recall, f1, support = precision_recall_fscore_support(
        y, yhat, labels=[0, 1, 2, 3], zero_division=0
    )
    per_class = pd.DataFrame({
        "cenario": scenario, "classe_4": range(4),
        "rotulo": [LABELS[i] for i in range(4)], "suporte": support,
        "precisao": precision, "recall": recall, "f1": f1,
    })
    per_class.to_csv(RESULTS / f"metricas_por_classe_{scenario}.csv", index=False)
    matrix = pd.DataFrame(confusion_matrix(y, yhat, labels=[0, 1, 2, 3]),
                          index=[f"real_{i}" for i in range(4)],
                          columns=[f"pred_{i}" for i in range(4)])
    matrix.to_csv(RESULTS / f"matriz_confusao_{scenario}.csv")

    # Uma coleta tem grupo fixo, mas duas coletas cruzam o limiar de solo em
    # algumas leituras; para avaliacao por coleta usa-se a classe majoritaria.
    collection = []
    for coleta, block in pred.groupby("Coleta", sort=True):
        target = int(block.Classe_4.mode().iloc[0])
        means = block[[f"prob_classe_{i}" for i in range(4)]].mean().to_numpy()
        collection.append({"Coleta": coleta, "Dia": int(block.Dia.iloc[0]),
                           "Vaso_id": block.Vaso_id.iloc[0], "n_leituras": len(block),
                           "classe_4_majoritaria": target,
                           "predicao_4": int(means.argmax()),
                           "acerto": int(means.argmax() == target),
                           "fracao_classe_majoritaria": float(block.Classe_4.eq(target).mean())})
    collection = pd.DataFrame(collection)
    collection.to_csv(RESULTS / f"resultados_por_coleta_{scenario}.csv", index=False)

    pot_condition = []
    for (pot, soil), block in pred.groupby(["Vaso_id", "Condicao_solo_binaria"], sort=True):
        target = int(block.Classe_4.iloc[0])
        means = block[[f"prob_classe_{i}" for i in range(4)]].mean().to_numpy()
        pot_condition.append({"Vaso_id": pot, "Condicao_solo_binaria": soil,
                              "n_leituras": len(block), "Classe_4": target,
                              "predicao_4": int(means.argmax()),
                              "acerto": int(means.argmax() == target)})
    pot_condition = pd.DataFrame(pot_condition)
    pot_condition.to_csv(RESULTS / f"resultados_vaso_condicao_{scenario}.csv", index=False)

    pots = []
    for pot, block in pred.groupby("Vaso_id", sort=True):
        actual = int(block.Classe_binaria_original.iloc[0] == 0)
        mean_inoculated_probability = float(
            (block.prob_classe_2 + block.prob_classe_3).mean()
        )
        pots.append({"Vaso_id": pot, "n_leituras": len(block),
                     "inoculado_real": actual,
                     "probabilidade_media_inoculado": mean_inoculated_probability,
                     "inoculado_predito": int(mean_inoculated_probability >= .5),
                     "acerto": int((mean_inoculated_probability >= .5) == actual)})
    pots = pd.DataFrame(pots)
    pots.to_csv(RESULTS / f"resultados_grupo_por_vaso_{scenario}.csv", index=False)

    return {
        "cenario": scenario, "n_leituras": len(pred),
        "acertos_4_classes": int(y.eq(yhat).sum()),
        "acuracia_4_classes": float(accuracy_score(y, yhat)),
        "acuracia_balanceada_4_classes": float(balanced_accuracy_score(y, yhat)),
        "f1_macro_4_classes": float(f1_score(y, yhat, average="macro")),
        "acuracia_grupo_inoculado_controle_por_leitura": float(
            np.mean(actual_inoculated == predicted_inoculated)
        ),
        "acuracia_condicao_solo_por_leitura": float(np.mean(actual_wet == predicted_wet)),
        "coletas_corretas": int(collection.acerto.sum()),
        "n_coletas": len(collection),
        "vasos_condicao_corretos": int(pot_condition.acerto.sum()),
        "n_vasos_condicao": len(pot_condition),
        "grupo_experimental_vasos_corretos": int(pots.acerto.sum()),
        "n_vasos": len(pots),
    }


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(BASE)
    assert len(data) == 52_486
    results = []
    for scenario, features in SCENARIOS.items():
        pred = evaluate(data, scenario, features)
        results.append(summarize(pred, scenario))
        pd.DataFrame(results).to_csv(RESULTS / "resumo_cenarios.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
