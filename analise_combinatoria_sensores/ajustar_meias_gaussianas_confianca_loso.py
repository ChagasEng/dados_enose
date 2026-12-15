"""Ajusta meias gaussianas a confianca das previsoes certas e erradas.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/ajustar_meias_gaussianas_confianca_loso.py
Usa previsoes LOSO ja salvas; nao retreina classificadores.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erf, erfinv
from scipy.stats import norm


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loso_55946_ponderado_solo_binario"
OUT = SOURCE / "analise_limiares_probabilidade" / "meias_gaussianas"
SCENARIOS = ("mq", "mq_ambiente")
MODELS = ("et", "rf", "tcn", "mlp", "knn", "ensemble")
LOWER, UPPER = 0.5, 1.0
SPAN = UPPER - LOWER
N = 55_946
EDGES = np.linspace(LOWER, UPPER, 26)


def fit_scale(distances: np.ndarray) -> float:
    """MLE do desvio da meia normal condicionada a 0 <= d <= 0,5."""
    squared_sum = float(np.dot(distances, distances))
    size = len(distances)

    def negative_log_likelihood(scale: float) -> float:
        normalizer = erf(SPAN / (np.sqrt(2) * scale))
        return (size * np.log(scale) + squared_sum / (2 * scale * scale)
                + size * np.log(normalizer))

    result = minimize_scalar(negative_log_likelihood, bounds=(0.001, 10),
                             method="bounded", options={"xatol": 1e-9})
    assert result.success
    return float(result.x)


def half_pdf(x: np.ndarray | float, scale: float, anchor: float):
    distance = (UPPER - x) if anchor == UPPER else (x - LOWER)
    return (np.sqrt(2 / np.pi) / scale *
            np.exp(-np.square(distance) / (2 * scale * scale)) /
            erf(SPAN / (np.sqrt(2) * scale)))


def half_cdf(x: np.ndarray | float, scale: float, anchor: float):
    z = erf(SPAN / (np.sqrt(2) * scale))
    if anchor == UPPER:
        return 1 - erf((UPPER - x) / (np.sqrt(2) * scale)) / z
    return erf((x - LOWER) / (np.sqrt(2) * scale)) / z


def mass_interval(scale: float, anchor: float, mass: float) -> tuple[float, float]:
    distance = np.sqrt(2) * scale * erfinv(
        mass * erf(SPAN / (np.sqrt(2) * scale))
    )
    if anchor == UPPER:
        return float(UPPER - distance), UPPER
    return LOWER, float(LOWER + distance)


def first_crossing(fn) -> float:
    x = np.linspace(LOWER, UPPER, 2001)
    values = fn(x)
    for i in range(len(x) - 1):
        if values[i] < 0 <= values[i + 1]:
            return float(brentq(fn, x[i], x[i + 1]))
    return np.nan


def full_normal_bin_probabilities(values: np.ndarray) -> np.ndarray:
    mean, sd = values.mean(), values.std(ddof=0)
    cdf = norm.cdf(EDGES, mean, sd)
    return np.diff((cdf - cdf[0]) / (cdf[-1] - cdf[0]))


def analyze(scenario: str, model: str) -> tuple[dict, dict | None]:
    pred = pd.read_csv(SOURCE / f"predicoes_{scenario}_{model}.csv")
    assert len(pred) == N and pred.linha_filtrada.equals(pd.Series(np.arange(N)))
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((0 <= p1) & (p1 <= 1)).all()
    confidence = np.maximum(p1, 1 - p1)
    correct = (p1 >= 0.5) == pred.Classe.to_numpy()
    assert np.array_equal(correct, pred.predicao.to_numpy() == pred.Classe.to_numpy())
    right, wrong = confidence[correct], confidence[~correct]
    scale_right = fit_scale(UPPER - right)
    scale_wrong = fit_scale(wrong - LOWER)
    right_pdf = lambda x: half_pdf(x, scale_right, UPPER)
    wrong_pdf = lambda x: half_pdf(x, scale_wrong, LOWER)
    prior_right, prior_wrong = len(right) / N, len(wrong) / N
    equal_crossing = first_crossing(lambda x: right_pdf(x) - wrong_pdf(x))
    weighted_crossing = first_crossing(lambda x:
        prior_right * right_pdf(x) - prior_wrong * wrong_pdf(x))

    fit_score = {}
    for label, values, scale, anchor in (
        ("acertos", right, scale_right, UPPER),
        ("erros", wrong, scale_wrong, LOWER),
    ):
        observed = np.histogram(values, bins=EDGES)[0] / len(values)
        half_probs = np.diff(half_cdf(EDGES, scale, anchor))
        full_probs = full_normal_bin_probabilities(values)
        assert np.isclose(half_probs.sum(), 1)
        fit_score[f"distancia_total_meia_{label}"] = float(
            0.5 * np.abs(observed - half_probs).sum()
        )
        fit_score[f"distancia_total_gaussiana_inteira_{label}"] = float(
            0.5 * np.abs(observed - full_probs).sum()
        )

    intervals = {}
    for mass in (0.70, 0.95):
        label = f"{int(100 * mass)}"
        fitted_right = mass_interval(scale_right, UPPER, mass)
        fitted_wrong = mass_interval(scale_wrong, LOWER, mass)
        empirical_right = (float(np.quantile(right, 1 - mass)), UPPER)
        empirical_wrong = (LOWER, float(np.quantile(wrong, mass)))
        intervals[f"faixa_{label}_acertos_inicio_meia"] = fitted_right[0]
        intervals[f"faixa_{label}_erros_fim_meia"] = fitted_wrong[1]
        intervals[f"faixa_{label}_acertos_inicio_empirica"] = empirical_right[0]
        intervals[f"faixa_{label}_erros_fim_empirica"] = empirical_wrong[1]
        intervals[f"sobreposicao_{label}_pontos_percentuais_meia"] = max(
            0, fitted_wrong[1] - fitted_right[0]
        ) * 100
        intervals[f"sobreposicao_{label}_pontos_percentuais_empirica"] = max(
            0, empirical_wrong[1] - empirical_right[0]
        ) * 100

    def cumulative_risk(t):
        right_tail = 1 - half_cdf(t, scale_right, UPPER)
        wrong_tail = 1 - half_cdf(t, scale_wrong, LOWER)
        a, b = prior_right * right_tail, prior_wrong * wrong_tail
        return np.divide(b, a + b, out=np.full_like(np.asarray(b), np.nan,
                                                  dtype=float), where=(a + b) > 0)

    candidate_grid = np.linspace(LOWER, 0.99, 4901)
    fitted_risk = cumulative_risk(candidate_grid)
    valid = np.flatnonzero(np.isfinite(fitted_risk) & (fitted_risk <= 0.01))
    half_threshold = float(candidate_grid[valid[0]]) if len(valid) else np.nan
    empirical_threshold = np.nan
    for t in np.round(np.arange(LOWER, 1, 0.01), 2):
        accepted = confidence >= t
        if accepted.any() and np.mean(~correct[accepted]) <= 0.01:
            empirical_threshold = float(t)
            break

    summary = {
        "cenario": scenario, "modelo": model, "leituras": N,
        "acertos": len(right), "erros": len(wrong),
        "escala_meia_gaussiana_acertos": scale_right,
        "escala_meia_gaussiana_erros": scale_wrong,
        "fracao_erros_confianca_exatamente_1": float(np.mean(wrong == 1)),
        "cruzamento_meias_pesos_iguais": equal_crossing,
        "cruzamento_meias_ponderado_incidencia": weighted_crossing,
        "limiar_meias_erro_cumulativo_ate_1pct": half_threshold,
        "limiar_empirico_erro_cumulativo_ate_1pct": empirical_threshold,
        **fit_score, **intervals,
    }
    special = None
    if scenario == "mq_ambiente" and model == "et":
        special = dict(confidence=confidence, correct=correct,
                       right=right, wrong=wrong, right_pdf=right_pdf,
                       wrong_pdf=wrong_pdf, right_scale=scale_right,
                       wrong_scale=scale_wrong, prior_right=prior_right,
                       prior_wrong=prior_wrong, intervals=intervals,
                       weighted_crossing=weighted_crossing,
                       half_threshold=half_threshold,
                       empirical_threshold=empirical_threshold,
                       cumulative_risk=cumulative_risk)
    return summary, special


def plot_et(main: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    width = 0.02
    edges = np.arange(0.50, 0.761, width)
    x = np.linspace(0.50, 0.76, 501)
    for values, pdf, color, label in (
        (main["right"], main["right_pdf"], "#2d8061", "Acertos"),
        (main["wrong"], main["wrong_pdf"], "#bc4b53", "Erros"),
    ):
        counts, _ = np.histogram(values, bins=edges)
        axes[0].stairs(counts, edges, color=color, alpha=0.55,
                       label=f"Dados reais: {label.lower()}")
        axes[0].plot(x, len(values) * pdf(x) * width, color=color,
                     linewidth=2.3, label=f"Meia gaussiana: {label.lower()}")
    axes[0].axvline(main["weighted_crossing"], color="#3b5c95",
                    linestyle="--", linewidth=1.7,
                    label=f"Cruzamento = {main['weighted_crossing']:.1%}")
    axes[0].set(xlim=(0.50, 0.76), xlabel="Confiança = max(P0, P1)",
                ylabel="Leituras por faixa de 2 pontos percentuais",
                title="Meias gaussianas na mesma escala")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8,
                   loc="upper left")

    items = [
        ("Erros 70%", 0.70, LOWER, main["intervals"]["faixa_70_erros_fim_meia"],
         main["intervals"]["faixa_70_erros_fim_empirica"], "#bc4b53"),
        ("Acertos 70%", 0.70, main["intervals"]["faixa_70_acertos_inicio_meia"],
         UPPER, main["intervals"]["faixa_70_acertos_inicio_empirica"], "#2d8061"),
        ("Erros 95%", 0.95, LOWER, main["intervals"]["faixa_95_erros_fim_meia"],
         main["intervals"]["faixa_95_erros_fim_empirica"], "#bc4b53"),
        ("Acertos 95%", 0.95, main["intervals"]["faixa_95_acertos_inicio_meia"],
         UPPER, main["intervals"]["faixa_95_acertos_inicio_empirica"], "#2d8061"),
    ]
    for y, (label, _mass, start, stop, empirical_endpoint, color) in enumerate(items):
        axes[1].barh(y, stop - start, left=start, height=0.55,
                     color=color, alpha=0.7)
        axes[1].scatter(empirical_endpoint, y, color="#222222", s=35,
                        marker="D", zorder=3)
        axes[1].text((start + stop) / 2, y,
                     f"{start:.1%} a {stop:.1%}", ha="center", va="center",
                     fontsize=9, color="white" if stop - start > 0.13 else "black")
    axes[1].set_yticks(range(4), [item[0] for item in items])
    axes[1].invert_yaxis()
    axes[1].set(xlim=(LOWER, UPPER), xlabel="Confiança do modelo",
                title="Faixas de 70% e 95% (losango = limite real)")
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Extra Trees com MQ + ambiente | 55.946 leituras LOSO", fontsize=12)
    fig.savefig(OUT / "meias_gaussianas_e_faixas_70_95_et.png", dpi=220)
    fig.savefig(OUT / "meias_gaussianas_e_faixas_70_95_et.pdf")
    plt.close(fig)

    grid = np.linspace(0.50, 0.85, 351)
    empirical = np.array([
        np.mean(~main["correct"][main["confidence"] >= t]) for t in grid
    ])
    fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
    ax.plot(grid, 100 * main["cumulative_risk"](grid),
            label="Erro previsto pelas meias gaussianas", color="#3b5c95", linewidth=2)
    ax.plot(grid, 100 * empirical, label="Erro observado", color="#222222",
            linestyle="--", linewidth=1.6)
    ax.axhline(1, color="#aa6a29", linestyle=":", label="Meta exemplo: 1% de erro")
    ax.axvline(main["half_threshold"], color="#3b5c95", linestyle=":",
               label=f"Meias gaussianas: {main['half_threshold']:.1%}")
    ax.axvline(main["empirical_threshold"], color="#222222", linestyle=":",
               label=f"Observado: {main['empirical_threshold']:.0%}")
    ax.set(xlabel="Limiar mínimo para dar uma classe",
           ylabel="Erros entre as leituras classificadas (%)",
           title="Erro previsto e observado em função do limiar")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(OUT / "erro_por_limiar_meias_gaussianas_et.png", dpi=220)
    fig.savefig(OUT / "erro_por_limiar_meias_gaussianas_et.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, special = [], None
    for scenario in SCENARIOS:
        for model in MODELS:
            row, maybe_special = analyze(scenario, model)
            rows.append(row)
            if maybe_special is not None:
                special = maybe_special
    assert len(rows) == 12 and special is not None
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "resumo_meias_gaussianas_todos_modelos.csv", index=False)
    plot_et(special)

    bands = []
    for mass in (70, 95):
        for label in ("acertos", "erros"):
            start = (special["intervals"][f"faixa_{mass}_{label}_inicio_meia"]
                     if label == "acertos" else LOWER)
            stop = (special["intervals"][f"faixa_{mass}_{label}_fim_meia"]
                    if label == "erros" else UPPER)
            empirical_start = (special["intervals"][f"faixa_{mass}_{label}_inicio_empirica"]
                               if label == "acertos" else LOWER)
            empirical_stop = (special["intervals"][f"faixa_{mass}_{label}_fim_empirica"]
                              if label == "erros" else UPPER)
            bands.append({"grupo": label, "massa": mass / 100,
                          "inicio_ajuste": start, "fim_ajuste": stop,
                          "inicio_observado": empirical_start,
                          "fim_observado": empirical_stop})
    pd.DataFrame(bands).to_csv(OUT / "faixas_70_95_et_mq_ambiente.csv", index=False)

    (OUT / "LEIA-ME.txt").write_text(
        """AJUSTE DE MEIAS GAUSSIANAS A CONFIANCA DE ACERTOS E ERROS

Para erros, ajustamos uma meia normal ancorada em confianca 0,50 e
decrescente ate 1,00. Para acertos, ajustamos a meia normal espelhada,
ancorada em 1,00 e crescente desde 0,50. O desvio foi estimado por
maxima verossimilhanca com truncamento ao intervalo permitido.
As duas curvas sao multiplicadas pela incidencia real de acertos/erros
ao mostrar contagens no mesmo eixo vertical e calcular cruzamentos.

As faixas 70% e 95% sao faixas que contem essa proporcao dos escores
de CADA grupo: para erros, da borda 0,50 ate seu quantil; para acertos,
do seu quantil ate 1,00. Elas NAO sao intervalos de confianca de 70%
ou 95% para a acuracia, nem o limiar de decisao de 70% ou 95%.

resumo_meias_gaussianas_todos_modelos.csv contem ajustes para os seis
modelos, com e sem ambiente, cruzamentos, faixas e comparacao de ajuste.
Distancia total e a diferenca entre frequencias observadas e previstas
em 25 faixas de 2 pontos percentuais; menor significa melhor ajuste.
Quando escala_meia_gaussiana_erros fica perto de 10, o ajuste atingiu
o limite superior da busca: ha erros com confianca muito alta e o
formato de meia gaussiana decrescente e inadequado para esse modelo.

faixas_70_95_et_mq_ambiente.csv contem limites previstos e observados.
Os PNG/PDF apresentam curvas, faixas e risco conforme o limiar.

O cruzamento de densidades nao define sozinho um limiar operacional.
O modelo deve ser conferido contra os dados reais, e a escolha final
de limiar requer custo aceitavel de erros versus indeterminacoes e
validacao sem ajustar o limiar nos vasos reservados para teste.
""",
        encoding="utf-8",
    )
    print(result[["cenario", "modelo", "cruzamento_meias_ponderado_incidencia",
                  "limiar_meias_erro_cumulativo_ate_1pct",
                  "limiar_empirico_erro_cumulativo_ate_1pct",
                  "distancia_total_meia_acertos", "distancia_total_gaussiana_inteira_acertos",
                  "distancia_total_meia_erros", "distancia_total_gaussiana_inteira_erros"]].to_string(index=False))
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
