"""Ajusta gaussianas para confianca de acertos e erros em cada modelo LOSO.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/ajustar_gaussianas_confianca_loso.py
O ajuste e descritivo: usa as previsoes LOSO ja salvas, sem retreinar.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loso_55946_ponderado_solo_binario"
OUT = SOURCE / "analise_limiares_probabilidade" / "gaussianas"
SCENARIOS = ("mq", "mq_ambiente")
MODELS = ("et", "rf", "tcn", "mlp", "knn", "ensemble")
LOWER, UPPER = 0.5, 1.0
TARGET_ERROR = 0.01
N = 55_946


def fitted_components(confidence: np.ndarray, correct: np.ndarray) -> dict:
    right, wrong = confidence[correct], confidence[~correct]
    mu_right, sd_right = float(right.mean()), float(right.std(ddof=0))
    mu_wrong, sd_wrong = float(wrong.mean()), float(wrong.std(ddof=0))
    prior_right, prior_wrong = len(right) / N, len(wrong) / N
    assert sd_right > 0 and sd_wrong > 0

    # A curva normal e ajustada por media/desvio; o traçado e normalizado
    # dentro do dominio possivel da confianca maxima binaria [0,5, 1].
    norm_right = float(norm.cdf(UPPER, mu_right, sd_right) -
                       norm.cdf(LOWER, mu_right, sd_right))
    norm_wrong = float(norm.cdf(UPPER, mu_wrong, sd_wrong) -
                       norm.cdf(LOWER, mu_wrong, sd_wrong))

    def pdf_right(x):
        return norm.pdf(x, mu_right, sd_right) / norm_right

    def pdf_wrong(x):
        return norm.pdf(x, mu_wrong, sd_wrong) / norm_wrong

    def gaussian_risk(t):
        tail_right = (norm.cdf(UPPER, mu_right, sd_right) -
                      norm.cdf(t, mu_right, sd_right)) / norm_right
        tail_wrong = (norm.cdf(UPPER, mu_wrong, sd_wrong) -
                      norm.cdf(t, mu_wrong, sd_wrong)) / norm_wrong
        good = prior_right * tail_right
        bad = prior_wrong * tail_wrong
        return np.divide(bad, bad + good, out=np.full_like(np.asarray(bad), np.nan,
                                                         dtype=float), where=(bad + good) > 0)

    return {
        "n_right": len(right), "n_wrong": len(wrong),
        "mu_right": mu_right, "sd_right": sd_right,
        "mu_wrong": mu_wrong, "sd_wrong": sd_wrong,
        "prior_right": prior_right, "prior_wrong": prior_wrong,
        "pdf_right": pdf_right, "pdf_wrong": pdf_wrong,
        "gaussian_risk": gaussian_risk,
        "fraction_exact_1_right": float(np.mean(right == 1)),
        "fraction_exact_1_wrong": float(np.mean(wrong == 1)),
    }


def first_crossing(fn) -> float:
    grid = np.linspace(LOWER, UPPER, 2_001)
    values = fn(grid)
    for i in range(len(grid) - 1):
        if values[i] < 0 <= values[i + 1]:
            return float(brentq(fn, grid[i], grid[i + 1]))
    return float("nan")


def analyze(scenario: str, model: str) -> tuple[dict, dict | None]:
    pred = pd.read_csv(SOURCE / f"predicoes_{scenario}_{model}.csv")
    assert len(pred) == N
    assert pred.linha_filtrada.equals(pd.Series(np.arange(N)))
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((0 <= p1) & (p1 <= 1)).all()
    confidence = np.maximum(p1, 1 - p1)
    correct = (p1 >= 0.5) == pred.Classe.to_numpy()
    assert np.array_equal(correct, pred.predicao.to_numpy() == pred.Classe.to_numpy())
    fit = fitted_components(confidence, correct)

    equal_cross = first_crossing(lambda x: fit["pdf_right"](x) - fit["pdf_wrong"](x))
    weighted_cross = first_crossing(lambda x:
        fit["prior_right"] * fit["pdf_right"](x) -
        fit["prior_wrong"] * fit["pdf_wrong"](x))

    dense_grid = np.linspace(LOWER, 0.99, 4_901)
    gaussian_risks = fit["gaussian_risk"](dense_grid)
    valid = np.flatnonzero(np.isfinite(gaussian_risks) &
                           (gaussian_risks <= TARGET_ERROR))
    gaussian_threshold = float(dense_grid[valid[0]]) if len(valid) else np.nan

    observed_grid = np.round(np.arange(LOWER, 1.00, 0.01), 2)
    observed_threshold = np.nan
    for threshold in observed_grid:
        accepted = confidence >= threshold
        if accepted.any() and np.mean(~correct[accepted]) <= TARGET_ERROR:
            observed_threshold = float(threshold)
            break

    actual_at_gaussian = np.nan
    if np.isfinite(gaussian_threshold):
        accepted = confidence >= gaussian_threshold
        actual_at_gaussian = float(np.mean(~correct[accepted])) if accepted.any() else np.nan

    summary = {
        "cenario": scenario, "modelo": model, "leituras": N,
        "acertos": fit["n_right"], "erros": fit["n_wrong"],
        "media_gaussiana_acertos": fit["mu_right"],
        "desvio_gaussiano_acertos": fit["sd_right"],
        "media_gaussiana_erros": fit["mu_wrong"],
        "desvio_gaussiano_erros": fit["sd_wrong"],
        "fracao_erros_confianca_exatamente_1": fit["fraction_exact_1_wrong"],
        "cruzamento_gaussianas_pesos_iguais": equal_cross,
        "cruzamento_gaussianas_ponderado_incidencia": weighted_cross,
        "limiar_gaussiano_erro_cumulativo_ate_1pct": gaussian_threshold,
        "erro_observado_no_limiar_gaussiano": actual_at_gaussian,
        "limiar_empirico_erro_cumulativo_ate_1pct": observed_threshold,
    }
    return summary, (dict(pred=pred, confidence=confidence, correct=correct,
                          fit=fit, equal_cross=equal_cross,
                          weighted_cross=weighted_cross,
                          gaussian_threshold=gaussian_threshold,
                          observed_threshold=observed_threshold)
                     if scenario == "mq_ambiente" and model == "et" else None)


def plot_main(main: dict) -> None:
    fit = main["fit"]
    confidence = main["confidence"]
    correct = main["correct"]
    x = np.linspace(LOWER, UPPER, 501)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), constrained_layout=True)

    bin_width = 0.02
    edges = np.arange(0.50, 0.741, bin_width)
    zoom_x = np.linspace(0.50, 0.74, 481)
    for values, color, label, pdf in (
        (confidence[correct], "#2e8061", f"Acertos (n={fit['n_right']:,})".replace(",", "."),
         fit["pdf_right"]),
        (confidence[~correct], "#bd4d54", f"Erros (n={fit['n_wrong']:,})".replace(",", "."),
         fit["pdf_wrong"]),
    ):
        counts, _ = np.histogram(values, bins=edges)
        axes[0].stairs(counts, edges, color=color, alpha=0.6, linewidth=1.4,
                       label=f"Dados reais: {label.split(' (')[0].lower()}")
        axes[0].plot(zoom_x, len(values) * pdf(zoom_x) * bin_width,
                     linewidth=2.2, color=color, label=f"Gaussiana: {label.lower()}")
    axes[0].axvline(main["weighted_cross"], color="#3b5c95", linestyle="--", linewidth=1.8,
                    label=f"Cruzamento ponderado = {main['weighted_cross']:.1%}")
    axes[0].axvline(0.70, color="#888888", linestyle=":", linewidth=1.2,
                    label="Limiar anterior = 70%")
    axes[0].set(xlim=(0.50, 0.74), xlabel="Confiança = maior entre P(classe 0) e P(classe 1)",
                ylabel="Leituras por faixa de 2 pontos percentuais",
                title="Degraus = dados reais; curvas = ajuste gaussiano")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].legend(frameon=False, fontsize=7.5)

    threshold_grid = np.linspace(0.50, 0.85, 351)
    gaussian_risk = fit["gaussian_risk"](threshold_grid)
    empirical_risk = []
    for t in threshold_grid:
        accepted = confidence >= t
        empirical_risk.append(float(np.mean(~correct[accepted])))
    axes[1].plot(threshold_grid, 100 * gaussian_risk, color="#3b5c95", linewidth=2.3,
                 label="Previsão das gaussianas ponderadas")
    axes[1].plot(threshold_grid, 100 * np.array(empirical_risk), color="#222222",
                 linewidth=1.5, linestyle="--", label="Erro observado")
    axes[1].axhline(1, color="#aa6a29", linestyle=":", linewidth=1.5,
                    label="Meta exemplo: 1% de erro")
    axes[1].axvline(main["gaussian_threshold"], color="#3b5c95", alpha=0.5,
                    linestyle=":", linewidth=1.3)
    axes[1].axvline(main["observed_threshold"], color="#222222", alpha=0.5,
                    linestyle=":", linewidth=1.3)
    axes[1].axvline(0.70, color="#888888", alpha=0.7,
                    linestyle="--", linewidth=1.2, label="Limiar anterior: 70%")
    axes[1].scatter([main["gaussian_threshold"]], [1], color="#3b5c95", s=35,
                    label=f"Gaussiana: {main['gaussian_threshold']:.1%}")
    axes[1].scatter([main["observed_threshold"]],
                    [100 * empirical_risk[np.abs(threshold_grid - main["observed_threshold"]).argmin()]],
                    color="#222222", s=35,
                    label=f"Observado: {main['observed_threshold']:.0%}")
    axes[1].set(xlabel="Limiar de confiança para decidir",
                ylabel="Erros entre decisões (%)",
                title="Incidência real pondera as duas gaussianas")
    axes[1].set_ylim(bottom=0)
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.suptitle("Extra Trees com MQ + ambiente | 55.946 leituras | LOSO por vaso", fontsize=12)
    fig.savefig(OUT / "gaussianas_acertos_erros_et_mq_ambiente.png", dpi=220)
    fig.savefig(OUT / "gaussianas_acertos_erros_et_mq_ambiente.pdf")
    plt.close(fig)

    curves = pd.DataFrame({
        "confianca": x,
        "densidade_gaussiana_acertos": fit["pdf_right"](x),
        "densidade_gaussiana_erros": fit["pdf_wrong"](x),
        "densidade_ponderada_acertos": fit["prior_right"] * fit["pdf_right"](x),
        "densidade_ponderada_erros": fit["prior_wrong"] * fit["pdf_wrong"](x),
        "risco_cumulativo_gaussiano": fit["gaussian_risk"](x),
    })
    curves.to_csv(OUT / "curvas_gaussianas_et_mq_ambiente.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, plot_data = [], None
    for scenario in SCENARIOS:
        for model in MODELS:
            row, special = analyze(scenario, model)
            rows.append(row)
            if special is not None:
                plot_data = special
    summary = pd.DataFrame(rows)
    assert len(summary) == 12 and plot_data is not None
    summary.to_csv(OUT / "resumo_gaussianas_todos_modelos.csv", index=False)
    plot_main(plot_data)
    (OUT / "LEIA-ME.txt").write_text(
        """AJUSTE GAUSSIANO DA CONFIANCA DAS PREVISOES LOSO

Fonte: 55.946 leituras de dez vasos. Para cada modelo/cenario, separou-se
a confianca max(P(0), P(1)) das previsoes certas e erradas. Uma normal
foi ajustada a cada grupo pela media e desvio padrao observados; as
curvas desenhadas foram normalizadas no intervalo possivel [0,5, 1].

Cruzamento com pesos iguais: ponto onde as duas densidades condicionais
sao iguais. No ET MQ+ambiente, fica perto de 70%, mas ignora que
acertos e erros tiveram incidencias muito diferentes. NAO deve ser
usado para justificar o limiar operacional de 70%.

Cruzamento ponderado: densidade de cada grupo multiplicada pela sua
incidencia observada. O grafico usa a MESMA escala de numero esperado
de leituras por faixa de 2 pontos percentuais para ambas as curvas.
Esse ponto significa apenas chance posterior de acerto/erro de 50%,
nao um erro operacional aceitavel.

Limiar gaussiano para 1% de erro: primeiro limiar em que a integral das
duas curvas ponderadas acima do limiar preve no maximo 1% de erros entre
as decisoes. O limiar empirico usa as leituras reais em passos de 1 pp.
O alvo de 1% e um exemplo para explicitar um criterio, nao uma meta
previamente estabelecida pelo estudo.

resumo_gaussianas_todos_modelos.csv: parametros e cruzamentos dos seis
modelos em dois cenarios. Valor vazio = nenhum ponto valido no dominio.
curvas_gaussianas_et_mq_ambiente.csv: valores das curvas do grafico.
gaussianas_acertos_erros_et_mq_ambiente.png/pdf: curvas e comparacao
entre erro previsto pelo ajuste e erro observado.

LIMITES: gaussianas comuns atribuem massa fora de [0,5, 1] e alguns
modelos produzem muitos escores exatamente 1, inclusive para erros.
Portanto, o ajuste e uma aproximacao e deve ser conferido contra a
frequencia empirica. As probabilidades de saida nao foram calibradas.
Como os limiares foram calculados nas mesmas previsoes LOSO usadas para
avaliar desempenho, eles sao exploratorios; validar em vasos novos ou
selecionar e calibrar o limiar dentro dos vasos de treino de cada fold.
""",
        encoding="utf-8",
    )
    print(summary[["cenario", "modelo", "cruzamento_gaussianas_pesos_iguais",
                   "cruzamento_gaussianas_ponderado_incidencia",
                   "limiar_gaussiano_erro_cumulativo_ate_1pct",
                   "limiar_empirico_erro_cumulativo_ate_1pct"]].to_string(index=False))
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
