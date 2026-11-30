"""Nested LOSO na base balanceada de 52.486 leituras.

Rodada externa: um vaso em teste. Rodada interna: outro vaso em teste e
o vaso externo ausente. Cada ajuste interno usa os oito vasos restantes.
Os ajustes internos sao compartilhados entre os dois sentidos de cada par
de vasos; os resultados externos sao as previsoes LOSO ja salvas, feitas
com nove vasos de treino e o vaso externo em teste.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from rodar_loso_balanceado_52486 import MEMBERS, OUT, SCENARIOS, probabilities


RESULTS = Path(__file__).resolve().parent / "nested_loso_52486"
PAIRS = RESULTS / "pares_internos"
SCENARIO_ORDER = ("mq", "mq_ambiente", "ambiente")
MODEL_ORDER = ("et", "rf", "tcn", "mlp", "knn", "ensemble")
CANDIDATES = [
    (scenario, model)
    for scenario in SCENARIO_ORDER
    for model in MODEL_ORDER
    if scenario != "ambiente" or model == "et"
]


def pair_path(i: int, j: int) -> Path:
    return PAIRS / f"par_{i:02d}_{j:02d}.json"


def score_by_pot(test: pd.DataFrame, probabilities_by_class1: np.ndarray) -> dict:
    result = {}
    predicted = (probabilities_by_class1 >= .5).astype(np.int8)
    for pot in sorted(test.Vaso_id.unique()):
        mask = test.Vaso_id.to_numpy() == pot
        actual = test.Classe.to_numpy()[mask]
        probability = probabilities_by_class1[mask]
        result[pot] = {
            "classe": int(actual[0]),
            "leituras": int(mask.sum()),
            "acuracia_leitura_no_vaso": float(np.mean(predicted[mask] == actual)),
            "acerto_vaso": int((np.mean(probability) >= .5) == int(actual[0])),
        }
    return result


def run_pair(data: pd.DataFrame, pots: list[str], i: int, j: int) -> None:
    path = pair_path(i, j)
    if path.exists():
        return
    held = {pots[i], pots[j]}
    train = data.loc[~data.Vaso_id.isin(held)]
    test = data.loc[data.Vaso_id.isin(held)]
    assert train.Vaso_id.nunique() == 8 and test.Vaso_id.nunique() == 2
    assert not (set(train.Coleta) & set(test.Coleta))
    scores = {}
    for scenario in SCENARIO_ORDER:
        members = ("et",) if scenario == "ambiente" else MEMBERS
        predictions = {}
        for model in members:
            p1 = probabilities(model, train, test, SCENARIOS[scenario])
            assert len(p1) == len(test) and np.isfinite(p1).all()
            predictions[model] = p1
            scores[f"{scenario}/{model}"] = score_by_pot(test, p1)
            print(f"Par {i:02d}-{j:02d}: {scenario}/{model}", flush=True)
        if scenario != "ambiente":
            ensemble = np.mean([predictions[model] for model in MEMBERS], axis=0)
            scores[f"{scenario}/ensemble"] = score_by_pot(test, ensemble)
    payload = {"vasos_excluidos_do_treino": sorted(held), "n_treino": len(train),
               "n_teste": len(test), "scores": scores}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_nested(data: pd.DataFrame, pots: list[str]) -> None:
    pair_results = {}
    for i, j in combinations(range(10), 2):
        path = pair_path(i, j)
        if not path.exists():
            raise RuntimeError(f"Falta o par {i}-{j}: {path}")
        pair_results[i, j] = json.loads(path.read_text(encoding="utf-8"))["scores"]

    selection_rows = []
    selected = {}
    for outer in range(10):
        scores = []
        for scenario, model in CANDIDATES:
            key = f"{scenario}/{model}"
            per_pot = []
            for inner in range(10):
                if outer == inner:
                    continue
                pair = (min(outer, inner), max(outer, inner))
                item = pair_results[pair][key][pots[inner]]
                per_pot.append(item)
            by_class = {
                label: float(np.mean([item["acuracia_leitura_no_vaso"]
                                      for item in per_pot if item["classe"] == label]))
                for label in (0, 1)
            }
            score = (by_class[0] + by_class[1]) / 2
            scores.append((score, scenario, model))
            selection_rows.append({"vaso_externo": pots[outer], "cenario": scenario,
                                   "modelo": model, "criterio_interno": score,
                                   "media_classe_0": by_class[0], "media_classe_1": by_class[1]})
        # Em empates, a ordem predefinida em CANDIDATES decide.
        best = max(scores, key=lambda item: item[0])
        selected[pots[outer]] = (best[1], best[2])

    predictions = []
    for pot, (scenario, model) in selected.items():
        saved = pd.read_csv(OUT / f"predicoes_{scenario}_{model}.csv")
        part = saved.loc[saved.Vaso_id.eq(pot)].copy()
        assert len(part) == int(data.Vaso_id.eq(pot).sum())
        part["cenario_selecionado"] = scenario
        part["modelo_selecionado"] = model
        predictions.append(part)
    pred = pd.concat(predictions).sort_values("linha_balanceada").reset_index(drop=True)
    assert len(pred) == len(data)
    assert pred.linha_balanceada.equals(data.linha_balanceada)
    assert pred.Classe.equals(data.Classe)

    by_collection = (pred.groupby(["Coleta", "Vaso_id", "Classe"], as_index=False)
                     .agg(n_leituras=("Classe", "size"),
                          probabilidade_media_classe_1=("probabilidade_classe_1", "mean")))
    by_collection["predicao_coleta"] = (by_collection.probabilidade_media_classe_1 >= .5).astype(int)
    by_collection["acerto_coleta"] = (by_collection.predicao_coleta == by_collection.Classe).astype(int)

    pot_rows = []
    for pot, part in pred.groupby("Vaso_id", sort=True):
        actual = int(part.Classe.iloc[0])
        probability = float(part.probabilidade_classe_1.mean())
        pot_rows.append({"vaso": pot, "classe": actual, "n_leituras": len(part),
                         "cenario_selecionado": part.cenario_selecionado.iloc[0],
                         "modelo_selecionado": part.modelo_selecionado.iloc[0],
                         "acuracia_leitura": float(np.mean(part.Classe == part.predicao)),
                         "probabilidade_media_classe_1": probability,
                         "predicao_vaso": int(probability >= .5),
                         "acerto_vaso": int((probability >= .5) == actual)})
    by_pot = pd.DataFrame(pot_rows)
    by_class = by_pot.groupby("classe").acuracia_leitura.mean()
    metrics = {
        "n_leituras": len(pred), "n_vasos": len(by_pot),
        "acuracia_leitura_pooled": float(accuracy_score(pred.Classe, pred.predicao)),
        "acuracia_balanceada_leitura_pooled": float(balanced_accuracy_score(pred.Classe, pred.predicao)),
        "f1_macro_leitura_pooled": float(f1_score(pred.Classe, pred.predicao, average="macro")),
        "media_acuracia_leitura_por_vaso": float(by_pot.acuracia_leitura.mean()),
        "media_balanceada_por_classe_de_vasos": float((by_class[0] + by_class[1]) / 2),
        "vasos_corretos": int(by_pot.acerto_vaso.sum()),
        "coletas_corretas": int(by_collection.acerto_coleta.sum()),
        "n_coletas": len(by_collection),
    }
    k = metrics["vasos_corretos"]
    metrics["clopper_pearson_vaso_95_inferior"] = 0.0 if k == 0 else float(beta.ppf(.025, k, 11 - k))
    metrics["clopper_pearson_vaso_95_superior"] = 1.0 if k == 10 else float(beta.ppf(.975, k + 1, 10 - k))
    pd.DataFrame(selection_rows).to_csv(RESULTS / "criterios_internos_por_vaso.csv", index=False)
    pred.to_csv(RESULTS / "predicoes_externas_aninhadas.csv", index=False)
    by_collection.to_csv(RESULTS / "resultados_por_coleta.csv", index=False)
    by_pot.to_csv(RESULTS / "resultados_por_vaso.csv", index=False)
    (RESULTS / "resumo.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS / "LEIA-ME.txt").write_text(
        "Nested LOSO sobre as mesmas 52.486 leituras da tabela original.\n"
        "LOSO externo: um vaso em teste, nove em treino.\n"
        "LOSO interno: dos nove, um em validacao, oito em treino.\n"
        "Treino interno feito para cada candidato: ET, RF, TCN, MLP, k-NN e\n"
        "ensemble nos cenarios MQ e MQ+ambiente; ET tambem no ambiente isolado.\n"
        "Criterio de selecao: media da acuracia por leitura de cada vaso interno,\n"
        "calculada primeiro por classe de vasos e depois entre as duas classes.\n"
        "Em empate, foi mantida a primeira configuracao da lista predefinida.\n"
        "Depois da selecao, a previsao externa do candidato escolhido foi lida\n"
        "do arquivo LOSO original: aquele modelo ja fora ajustado apenas nos\n"
        "outros nove vasos. Sua previsao do vaso externo nao participou da\n"
        "selecao interna. Nenhum modelo foi selecionado pelo teste externo.\n"
        "A base de 52.486 foi balanceada antes dos folds e houve selecao previa\n"
        "de cinco coletas e cinco MQ com os mesmos dez vasos; a aninhada nao\n"
        "corrige essas decisoes anteriores. Interpretar como exploratoria.\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(by_pot.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=2, type=int)
    parser.add_argument("--pairs-start", type=int, default=0)
    parser.add_argument("--pairs-stop", type=int, default=45)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    PAIRS.mkdir(exist_ok=True)
    data = pd.read_csv(OUT / "base_balanceada.csv")
    assert len(data) == 52_486 and data.Classe.value_counts().to_dict() == {0: 26_243, 1: 26_243}
    pots = sorted(data.Vaso_id.unique())
    assert len(pots) == 10
    if not args.summarize_only:
        all_pairs = list(combinations(range(10), 2))
        pairs = [tuple(args.pair)] if args.pair else all_pairs[args.pairs_start:args.pairs_stop]
        for i, j in pairs:
            if not (0 <= i < j < 10):
                raise ValueError((i, j))
            run_pair(data, pots, i, j)
    if args.pair is None and args.pairs_start == 0 and args.pairs_stop == 45:
        summarize_nested(data, pots)


if __name__ == "__main__":
    main()
