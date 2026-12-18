"""Refaz a comparacao de classificadores com quatro classes e LOSO por vaso."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from preparar_quatro_classes_52486 import BASE, FEATURES_ENV, FEATURES_MQ, LABELS, OUT


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "08_10_2026_xtcn_solo_medio" / "scripts"))
from comparar_rf_xtcn_medias_ambiente import (  # noqa: E402
    BATCH, EPOCHS, STRIDE, WINDOW, XTCN, make_windows,
)

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

RESULTS = OUT / "resultados_todos_loso"
ET_RESULTS = OUT / "resultados_et_loso"
SCENARIOS = {
    "mq": FEATURES_MQ,
    "mq_ambiente": [*FEATURES_MQ, *FEATURES_ENV],
}
MODELS = ("et", "rf", "tcn", "mlp", "knn")


def tcn_probabilities(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    scaler = StandardScaler().fit(train[features].to_numpy(np.float32))
    # O gerador original atribui a cada janela o rotulo da primeira leitura
    # da coleta. Nesta base, ele coincide com a classe majoritaria em todas.
    for _, block in train.groupby("Coleta"):
        labels = block.Classe_4
        assert int(labels.iloc[0]) == int(labels.mode().iloc[0])
    # A funcao de janelas do estudo original espera a coluna chamada Classe.
    xtr, ytr, _ = make_windows(train.rename(columns={"Classe_4": "Classe"}), features, scaler)
    xte, _, test_groups = make_windows(test.rename(columns={"Classe_4": "Classe"}), features, scaler)
    counts = np.bincount(ytr, minlength=4)
    assert len(counts) == 4 and np.all(counts > 0)
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
                        batch_size=BATCH, shuffle=True)
    network = XTCN(len(features))
    network.head[-1] = nn.Linear(32, 4)
    weights = torch.tensor(len(ytr) / (4 * counts), dtype=torch.float32)
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for _ in range(EPOCHS):
        network.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(network(xb), yb).backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        window_prob = np.concatenate([
            torch.softmax(network(torch.from_numpy(xte[i:i + BATCH])), dim=1).numpy()
            for i in range(0, len(xte), BATCH)
        ])
    predictions = []
    offset = 0
    for collection, block in test.sort_values(["Coleta", "Tempo"]).groupby("Coleta", sort=False):
        n = len(block)
        starts = list(range(0, max(1, n - WINDOW + 1), STRIDE))
        if n >= WINDOW and starts[-1] != n - WINDOW:
            starts.append(n - WINDOW)
        probabilities = window_prob[offset:offset + len(starts)]
        groups = test_groups[offset:offset + len(starts)]
        assert len(probabilities) == len(starts) and np.all(groups == collection)
        offset += len(starts)
        total = np.zeros((n, 4))
        coverage = np.zeros(n, dtype=int)
        for start, probability in zip(starts, probabilities):
            stop = min(n, start + WINDOW)
            total[start:stop] += probability
            coverage[start:stop] += 1
        assert np.all(coverage > 0)
        predictions.append(pd.DataFrame(total / coverage[:, None], index=block.index))
    assert offset == len(window_prob)
    result = pd.concat(predictions).reindex(test.index).to_numpy()
    assert result.shape == (len(test), 4)
    return result


def model_probabilities(name: str, train: pd.DataFrame, test: pd.DataFrame,
                        features: list[str]) -> np.ndarray:
    if name == "rf":
        fitted = RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=6, class_weight="balanced"
        ).fit(train[features], train.Classe_4)
    elif name == "mlp":
        fitted = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=.001,
                          batch_size=2048, early_stopping=True, validation_fraction=.15,
                          n_iter_no_change=12, max_iter=250, random_state=42),
        ).fit(train[features], train.Classe_4)
    elif name == "knn":
        fitted = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=2)
        ).fit(train[features], train.Classe_4)
    elif name == "tcn":
        return tcn_probabilities(train, test, features)
    else:
        raise ValueError(name)
    assert list(fitted.classes_) == [0, 1, 2, 3]
    return fitted.predict_proba(test[features])


def evaluate(data: pd.DataFrame, scenario: str, name: str,
             folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    path = RESULTS / f"predicoes_{scenario}_{name}.csv"
    if path.exists():
        pred = pd.read_csv(path)
        assert pred.linha_balanceada.equals(data.linha_balanceada)
        assert pred.Classe_4.equals(data.Classe_4)
        return pred
    if name == "et":
        pred = pd.read_csv(ET_RESULTS / f"predicoes_{scenario}.csv")
        assert pred.linha_balanceada.equals(data.linha_balanceada)
        assert pred.Classe_4.equals(data.Classe_4)
        pred.to_csv(path, index=False)
        return pred

    features = SCENARIOS[scenario]
    parts = []
    for fold, (fit_idx, test_idx) in enumerate(folds, 1):
        train, test = data.iloc[fit_idx], data.iloc[test_idx]
        assert not (set(train.Vaso_id) & set(test.Vaso_id))
        assert not (set(train.Coleta) & set(test.Coleta))
        probabilities = model_probabilities(name, train, test, features)
        assert probabilities.shape == (len(test), 4)
        assert np.isfinite(probabilities).all()
        part = test[["linha_balanceada", "Coleta", "Dia", "Vaso_id",
                     "Classe_binaria_original", "Condicao_solo_binaria", "Classe_4"]].copy()
        part["fold"] = fold
        for class_id in range(4):
            part[f"prob_classe_{class_id}"] = probabilities[:, class_id]
        part["predicao_4"] = probabilities.argmax(axis=1)
        parts.append(part)
        print(f"{scenario}/{name}: rodada {fold}/10", flush=True)
    pred = pd.concat(parts).sort_values("linha_balanceada").reset_index(drop=True)
    assert len(pred) == len(data)
    assert pred.linha_balanceada.equals(data.linha_balanceada)
    pred.to_csv(path, index=False)
    return pred


def ensemble_prediction(parts: list[pd.DataFrame], scenario: str) -> pd.DataFrame:
    base = parts[0][["linha_balanceada", "Coleta", "Dia", "Vaso_id",
                     "Classe_binaria_original", "Condicao_solo_binaria", "Classe_4", "fold"]].copy()
    keys = list(base.columns)
    for part in parts[1:]:
        assert part[keys].equals(base)
    for class_id in range(4):
        col = f"prob_classe_{class_id}"
        base[col] = np.mean([part[col].to_numpy() for part in parts], axis=0)
    base["predicao_4"] = base[[f"prob_classe_{i}" for i in range(4)]].to_numpy().argmax(axis=1)
    base.to_csv(RESULTS / f"predicoes_{scenario}_ensemble.csv", index=False)
    return base


def metrics(pred: pd.DataFrame, scenario: str, model: str) -> tuple[dict, pd.DataFrame]:
    y, yhat = pred.Classe_4, pred.predicao_4
    precision, recall, f1, support = precision_recall_fscore_support(
        y, yhat, labels=[0, 1, 2, 3], zero_division=0
    )
    by_class = pd.DataFrame({
        "cenario": scenario, "modelo": model, "classe_4": range(4),
        "rotulo": [LABELS[i] for i in range(4)], "leituras": support,
        "precisao": precision, "recall": recall, "f1": f1,
    })
    matrix = pd.DataFrame(confusion_matrix(y, yhat, labels=[0, 1, 2, 3]),
                          index=[f"real_{i}" for i in range(4)],
                          columns=[f"pred_{i}" for i in range(4)])
    matrix.to_csv(RESULTS / f"matriz_confusao_{scenario}_{model}.csv")
    row = {"cenario": scenario, "modelo": model, "n_leituras": len(pred),
           "acertos": int(y.eq(yhat).sum()),
           "acuracia": float(accuracy_score(y, yhat)),
           "acuracia_balanceada": float(balanced_accuracy_score(y, yhat)),
           "recall_macro": float(recall.mean()),
           "f1_macro": float(f1_score(y, yhat, average="macro"))}
    return row, by_class


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    data = pd.read_csv(BASE)
    assert len(data) == 52_486 and data.Vaso_id.nunique() == 10
    folds = list(LeaveOneGroupOut().split(data, data.Classe_4, data.Vaso_id))
    assert len(folds) == 10
    rows, classes = [], []
    for scenario in SCENARIOS:
        parts = []
        for name in MODELS:
            pred = evaluate(data, scenario, name, folds)
            parts.append(pred)
            row, by_class = metrics(pred, scenario, name)
            rows.append(row)
            classes.append(by_class)
            pd.DataFrame(rows).to_csv(RESULTS / "tabela_modelos_parcial.csv", index=False)
        ensemble = ensemble_prediction(parts, scenario)
        row, by_class = metrics(ensemble, scenario, "ensemble")
        rows.append(row)
        classes.append(by_class)
    summary = pd.DataFrame(rows)
    by_class = pd.concat(classes, ignore_index=True)
    assert len(summary) == 12 and len(by_class) == 48
    assert np.allclose(summary.acuracia_balanceada, summary.recall_macro)
    summary.to_csv(RESULTS / "tabela_modelos_quatro_classes.csv", index=False)
    by_class.to_csv(RESULTS / "metricas_por_classe_todos_modelos.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
