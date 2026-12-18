"""Ajusta normal dobrada com deslocamento livre aos escores LOSO binários.

Distância dos erros: confiança - 0,5. Distância dos acertos: 1 - confiança.
Cada distribuição é condicionada ao intervalo observado de 0 a 0,5.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import foldnorm

from ajustar_meias_gaussianas_confianca_loso import (
    EDGES, LOWER, MODELS, N, SCENARIOS, SOURCE, UPPER,
    first_crossing, full_normal_bin_probabilities, half_cdf, half_pdf,
)


OUT = SOURCE / "analise_limiares_probabilidade" / "normal_dobrada"
SPAN = UPPER - LOWER


def fit_folded(distances: np.ndarray) -> tuple[float, float]:
    """MLE da distribuição |N(mu, sigma²)| truncada em distância <= 0,5."""
    def loss(parameters: np.ndarray) -> float:
        mu, log_sigma = parameters
        sigma = np.exp(log_sigma)
        shape = mu / sigma
        mass = foldnorm.cdf(SPAN, shape, scale=sigma)
        if mass <= 0 or not np.isfinite(mass):
            return 1e100
        values = foldnorm.logpdf(distances, shape, scale=sigma)
        if not np.isfinite(values).all():
            return 1e100
        return -float(np.sum(values) - len(distances) * np.log(mass))

    starts = [(0.0, 0.1), (0.0, 0.3), (0.15, 0.1), (0.35, 0.1), (0.5, 0.25)]
    fits = [minimize(loss, (mu, np.log(sigma)), method="L-BFGS-B",
                     bounds=((0.0, 0.5), (np.log(0.001), np.log(10.0))),
                     options={"maxiter": 300}) for mu, sigma in starts]
    best = min((r for r in fits if np.isfinite(r.fun)), key=lambda r: r.fun)
    return float(best.x[0]), float(np.exp(best.x[1]))


def cdf_distance(distance: np.ndarray | float, mu: float, sigma: float):
    shape = mu / sigma
    return foldnorm.cdf(distance, shape, scale=sigma) / foldnorm.cdf(
        SPAN, shape, scale=sigma)


def pdf_confidence(confidence: np.ndarray | float, mu: float, sigma: float,
                   anchor: float):
    distance = UPPER - confidence if anchor == UPPER else confidence - LOWER
    shape = mu / sigma
    return foldnorm.pdf(distance, shape, scale=sigma) / foldnorm.cdf(
        SPAN, shape, scale=sigma)


def distance_quantile(mass: float, mu: float, sigma: float) -> float:
    shape = mu / sigma
    target = mass * foldnorm.cdf(SPAN, shape, scale=sigma)
    return float(foldnorm.ppf(target, shape, scale=sigma))


def analyze(scenario: str, model: str):
    frame = pd.read_csv(SOURCE / f"predicoes_{scenario}_{model}.csv")
    assert len(frame) == N
    p1 = frame.probabilidade_classe_1.to_numpy()
    confidence = np.maximum(p1, 1 - p1)
    correct = (p1 >= 0.5) == frame.Classe.to_numpy()
    right, wrong = confidence[correct], confidence[~correct]
    mu_r, sigma_r = fit_folded(UPPER - right)
    mu_w, sigma_w = fit_folded(wrong - LOWER)
    prior_r, prior_w = len(right) / N, len(wrong) / N
    pdf_r = lambda x: pdf_confidence(x, mu_r, sigma_r, UPPER)
    pdf_w = lambda x: pdf_confidence(x, mu_w, sigma_w, LOWER)
    crossing = first_crossing(lambda x: prior_r * pdf_r(x) - prior_w * pdf_w(x))

    row = {"cenario": scenario, "modelo": model, "leituras": N,
           "acertos": len(right), "erros": len(wrong),
           "mu_distancia_acertos": mu_r, "sigma_acertos": sigma_r,
           "mu_distancia_erros": mu_w, "sigma_erros": sigma_w,
           "cruzamento_ponderado_incidencia": crossing}
    coverage_wrong = lambda x: cdf_distance(x - LOWER, mu_w, sigma_w)
    coverage_right = lambda x: cdf_distance(UPPER - x, mu_r, sigma_r)
    coverage_meeting = brentq(lambda x: coverage_wrong(x) - coverage_right(x),
                              LOWER, UPPER)
    row["encontro_coberturas_confianca_dobrada"] = coverage_meeting
    row["cobertura_no_encontro_dobrada"] = coverage_wrong(coverage_meeting)
    grid = np.linspace(LOWER, UPPER, 5001)
    sorted_right, sorted_wrong = np.sort(right), np.sort(wrong)
    observed_wrong = np.searchsorted(sorted_wrong, grid, side="right") / len(wrong)
    observed_right = (len(right) - np.searchsorted(sorted_right, grid, side="left")) / len(right)
    observed_meeting_index = int(np.argmin(np.abs(observed_wrong - observed_right)))
    row["encontro_coberturas_confianca_observado"] = grid[observed_meeting_index]
    row["cobertura_no_encontro_observada"] = (
        observed_wrong[observed_meeting_index] + observed_right[observed_meeting_index]
    ) / 2
    for name, values, mu, sigma, anchor in (
        ("acertos", right, mu_r, sigma_r, UPPER),
        ("erros", wrong, mu_w, sigma_w, LOWER),
    ):
        actual = np.histogram(values, bins=EDGES)[0] / len(values)
        distances = UPPER - EDGES[::-1] if anchor == UPPER else EDGES - LOWER
        predicted = np.diff(cdf_distance(distances, mu, sigma))
        if anchor == UPPER:
            predicted = predicted[::-1]
        row[f"distancia_total_dobrada_{name}"] = 0.5 * np.abs(actual - predicted).sum()
        row[f"distancia_total_inteira_{name}"] = 0.5 * np.abs(
            actual - full_normal_bin_probabilities(values)).sum()
    for label, mass in (("68", 0.6827), ("70", 0.70), ("95", 0.95), ("99", 0.99)):
        right_start = UPPER - distance_quantile(mass, mu_r, sigma_r)
        wrong_end = LOWER + distance_quantile(mass, mu_w, sigma_w)
        empirical_right_start = np.quantile(right, 1 - mass)
        empirical_wrong_end = np.quantile(wrong, mass)
        row[f"faixa_{label}_acertos_inicio_dobrada"] = right_start
        row[f"faixa_{label}_erros_fim_dobrada"] = wrong_end
        row[f"faixa_{label}_acertos_inicio_observado"] = empirical_right_start
        row[f"faixa_{label}_erros_fim_observado"] = empirical_wrong_end
        row[f"sobreposicao_{label}_dobrada_pp"] = max(0.0, wrong_end - right_start) * 100
        row[f"sobreposicao_{label}_observada_pp"] = max(
            0.0, empirical_wrong_end - empirical_right_start) * 100

    special = None
    if scenario == "mq_ambiente" and model == "et":
        special = dict(row=row, right=right, wrong=wrong, pdf_r=pdf_r, pdf_w=pdf_w)
    return row, special


def plot_special(special):
    row = special["row"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), constrained_layout=True)
    edges = np.arange(0.5, 0.761, 0.02)
    x = np.linspace(0.5, 0.76, 501)
    for values, pdf, color, name in (
        (special["right"], special["pdf_r"], "#28745b", "Acertos"),
        (special["wrong"], special["pdf_w"], "#b4464c", "Erros"),
    ):
        count, _ = np.histogram(values, bins=edges)
        axes[0].stairs(count, edges, color=color, alpha=0.65,
                       label=f"Observado: {name.lower()}")
        axes[0].plot(x, len(values) * pdf(x) * 0.02, color=color,
                     linewidth=2.2, label=f"Normal dobrada: {name.lower()}")
    if np.isfinite(row["cruzamento_ponderado_incidencia"]):
        axes[0].axvline(row["cruzamento_ponderado_incidencia"], color="#345d95",
                        linestyle="--", label=f"Cruzamento: {row['cruzamento_ponderado_incidencia']:.1%}")
    axes[0].set(xlim=(0.5, 0.76), xlabel="Confiança = max(P0, P1)",
                ylabel="Leituras por faixa de 2 pontos percentuais",
                title="Curvas e frequências observadas")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.15)

    bands = [
        ("Erros 70%", LOWER, row["faixa_70_erros_fim_dobrada"],
         row["faixa_70_erros_fim_observado"], "#b4464c"),
        ("Acertos 70%", row["faixa_70_acertos_inicio_dobrada"], UPPER,
         row["faixa_70_acertos_inicio_observado"], "#28745b"),
        ("Erros 95%", LOWER, row["faixa_95_erros_fim_dobrada"],
         row["faixa_95_erros_fim_observado"], "#b4464c"),
        ("Acertos 95%", row["faixa_95_acertos_inicio_dobrada"], UPPER,
         row["faixa_95_acertos_inicio_observado"], "#28745b"),
    ]
    for y, (name, start, end, observed, color) in enumerate(bands):
        axes[1].barh(y, end-start, left=start, height=0.55, color=color, alpha=0.7)
        axes[1].scatter(observed, y, marker="D", color="#222", s=30, zorder=3)
        axes[1].text((start+end)/2, y, f"{start:.1%} a {end:.1%}",
                     ha="center", va="center", fontsize=9,
                     color="white" if end-start > 0.13 else "black")
    axes[1].set_yticks(range(4), [item[0] for item in bands])
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0.5, 1.0), xlabel="Confiança do modelo",
                title="Faixas da normal dobrada (losango = observado)")
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].grid(axis="y", alpha=0.15)
    fig.suptitle("Extra Trees com MQ + ambiente | normal dobrada livre", fontsize=12)
    fig.savefig(OUT / "normal_dobrada_et_mq_ambiente.png", dpi=220)
    fig.savefig(OUT / "normal_dobrada_et_mq_ambiente.pdf")
    plt.close(fig)


def plot_coverage(special):
    row = special["row"]
    x = np.linspace(LOWER, UPPER, 1001)
    fitted_wrong = cdf_distance(x - LOWER, row["mu_distancia_erros"], row["sigma_erros"])
    fitted_right = cdf_distance(UPPER - x, row["mu_distancia_acertos"],
                                row["sigma_acertos"])
    sorted_right = np.sort(special["right"])
    sorted_wrong = np.sort(special["wrong"])
    actual_wrong = np.searchsorted(sorted_wrong, x, side="right") / len(sorted_wrong)
    actual_right = (len(sorted_right) - np.searchsorted(sorted_right, x, side="left")) / len(sorted_right)

    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    ax.plot(x, 100 * fitted_right, color="#28745b", linewidth=2.4,
            label="Acertos: fração com confiança ≥ x (normal dobrada)")
    ax.plot(x, 100 * fitted_wrong, color="#b4464c", linewidth=2.4,
            label="Erros: fração com confiança ≤ x (normal dobrada)")
    ax.plot(x, 100 * actual_right, color="#28745b", alpha=0.55, linewidth=1.3,
            linestyle="--", label="Acertos observados")
    ax.plot(x, 100 * actual_wrong, color="#b4464c", alpha=0.55, linewidth=1.3,
            linestyle="--", label="Erros observados")
    for mass, label in ((0.6827, "68,3%"), (0.95, "95%"), (0.99, "99%")):
        ax.axhline(100 * mass, color="#777777", alpha=0.6, linestyle=":")
        ax.text(0.505, 100 * mass + 1.1, label, fontsize=9, color="#555555")
    for name, color, endpoint in (
        ("acertos", "#28745b", row["faixa_95_acertos_inicio_dobrada"]),
        ("erros", "#b4464c", row["faixa_95_erros_fim_dobrada"]),
    ):
        ax.scatter(endpoint, 95, color=color, s=65, zorder=5)
        ax.axvline(endpoint, ymax=0.95, color=color, alpha=0.35, linestyle=":")
        ax.annotate(f"{name}: {endpoint:.1%}", xy=(endpoint, 95),
                    xytext=(0, -21), textcoords="offset points",
                    ha="center", color=color, fontsize=8)
    x_meeting = row["encontro_coberturas_confianca_dobrada"]
    y_meeting = 100 * row["cobertura_no_encontro_dobrada"]
    ax.scatter(x_meeting, y_meeting, color="#243b66", s=80, zorder=6)
    ax.annotate(f"Encontro: {x_meeting:.1%} de confiança, {y_meeting:.1f}% de cobertura",
                xy=(x_meeting, y_meeting), xytext=(0.705, 76),
                arrowprops={"arrowstyle": "->", "color": "#243b66"},
                fontsize=9, color="#243b66")
    ax.set(xlim=(LOWER, UPPER), ylim=(0, 103),
           xlabel="Confiança do modelo, x = max(P0, P1)",
           ylabel="Leituras do grupo dentro da faixa (%)",
           title="Normal dobrada: cobertura das faixas versus confiança do modelo\n"
                 "Extra Trees com MQ + ambiente | 55.946 leituras LOSO")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.31), ncol=2,
              frameon=False, fontsize=8)
    ax.grid(alpha=0.17)
    fig.savefig(OUT / "cobertura_68_95_99_versus_confianca_et.png", dpi=220,
                bbox_inches="tight")
    fig.savefig(OUT / "cobertura_68_95_99_versus_confianca_et.pdf",
                bbox_inches="tight")
    plt.close(fig)


def plot_mirror_shape(special):
    """Mostra as densidades completas; fora de [0,5, 1] há só reflexo."""
    row = special["row"]
    fig, ax = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    ax.axvspan(0, LOWER, color="#f2f2f2", zorder=0)
    ax.axvspan(UPPER, 1.5, color="#f2f2f2", zorder=0)
    width = 0.02
    bins = np.linspace(LOWER, UPPER, 26)
    for values, mu, sigma, anchor, color, label in (
        (special["wrong"], row["mu_distancia_erros"], row["sigma_erros"],
         LOWER, "#b4464c", "Erros"),
        (special["right"], row["mu_distancia_acertos"], row["sigma_acertos"],
         UPPER, "#28745b", "Acertos"),
    ):
        actual, _ = np.histogram(values, bins=bins)
        ax.stairs(100 * actual / len(values), bins, color=color, alpha=0.55,
                  linewidth=1.2, label=f"{label}: frequências observadas")
        real_x = np.linspace(LOWER, UPPER, 600)
        real_y = 100 * width * pdf_confidence(real_x, mu, sigma, anchor)
        ax.plot(real_x, real_y, color=color, linewidth=2.6,
                label=f"{label}: normal dobrada ajustada")
        mirror_x = 2 * anchor - real_x
        order = np.argsort(mirror_x)
        ax.plot(mirror_x[order], real_y[order], color=color,
                linewidth=1.8, linestyle="--", alpha=0.7)
    ax.axvline(LOWER, color="#555", linewidth=1)
    ax.axvline(UPPER, color="#555", linewidth=1)
    ax.text(0.25, 0.94, "ESPELHO\nsem leituras", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color="#666")
    ax.text(0.75, 0.94, "CONFIANÇA REAL\n50% a 100%", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color="#333")
    ax.text(1.25, 0.94, "ESPELHO\nsem leituras", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, color="#666")
    ax.set(xlim=(0, 1.5), ylim=(0, None),
           xlabel="Posição no desenho; somente 50% a 100% são confiança do modelo",
           ylabel="Leituras do grupo por faixa de 2 pontos percentuais (%)",
           title="Forma das distribuições espelhadas | Extra Trees com MQ + ambiente\n"
                 "Cada grupo tem sua própria escala de 100%; o cruzamento não define um limiar")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5],
                  ["0%", "25%", "50%", "75%", "100%", "125%", "150%"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.15)
    fig.savefig(OUT / "forma_das_normais_dobradas_com_espelho_et.png", dpi=220,
                bbox_inches="tight")
    fig.savefig(OUT / "forma_das_normais_dobradas_com_espelho_et.pdf",
                bbox_inches="tight")
    plt.close(fig)


def export_mirror_table(special):
    """Salva os pontos por faixa usados no gráfico de densidades espelhadas."""
    row = special["row"]
    edges = np.linspace(LOWER, UPPER, 26)
    centers = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    right_counts, _ = np.histogram(special["right"], bins=edges)
    wrong_counts, _ = np.histogram(special["wrong"], bins=edges)
    fit_right_pct = 100 * width * pdf_confidence(
        centers, row["mu_distancia_acertos"], row["sigma_acertos"], UPPER)
    fit_wrong_pct = 100 * width * pdf_confidence(
        centers, row["mu_distancia_erros"], row["sigma_erros"], LOWER)
    table = pd.DataFrame({
        "faixa_inicio": edges[:-1],
        "faixa_fim": edges[1:],
        "confianca_centro": centers,
        "leituras_total_observadas": right_counts + wrong_counts,
        "acertos_observados": right_counts,
        "erros_observados": wrong_counts,
        "acertos_observados_pct_do_grupo": 100 * right_counts / len(special["right"]),
        "erros_observados_pct_do_grupo": 100 * wrong_counts / len(special["wrong"]),
        "acertos_curva_pct_do_grupo_no_centro": fit_right_pct,
        "erros_curva_pct_do_grupo_no_centro": fit_wrong_pct,
        "acertos_curva_contagem_esperada_no_centro": fit_right_pct * len(special["right"]) / 100,
        "erros_curva_contagem_esperada_no_centro": fit_wrong_pct * len(special["wrong"]) / 100,
        "posicao_espelho_acertos": 2 * UPPER - centers,
        "posicao_espelho_erros": 2 * LOWER - centers,
    })
    assert int(table["leituras_total_observadas"].sum()) == N
    assert int(table["acertos_observados"].sum()) == len(special["right"])
    assert int(table["erros_observados"].sum()) == len(special["wrong"])
    table.to_csv(OUT / "tabela_grafico_espelhado_et_mq_ambiente_2pp.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, special = [], None
    for scenario in SCENARIOS:
        for model in MODELS:
            row, current = analyze(scenario, model)
            rows.append(row)
            if current is not None:
                special = current
    pd.DataFrame(rows).to_csv(OUT / "resumo_normal_dobrada_todos_modelos.csv", index=False)
    plot_special(special)
    plot_coverage(special)
    plot_mirror_shape(special)
    export_mirror_table(special)
    (OUT / "LEIA-ME.txt").write_text(
        "NORMAL DOBRADA NOS ESCORES LOSO BINARIOS\n\n"
        "D_erros = confianca - 0,5; D_acertos = 1 - confianca. "
        "Cada D foi ajustado como |N(mu,sigma²)| condicionado a 0 <= D <= 0,5.\n"
        "A meia normal anterior e o caso particular mu=0. O ajuste livre permite mu>0.\n\n"
        "Para mu=0 sem truncamento: P(D <= z*sigma) = 2*Phi(z)-1. "
        "Portanto 70% requer z=1,036; 90% requer z=1,645; "
        "95% requer z=1,960. O z=1,645 para 95% corresponde a "
        "P(Z<=z) de uma normal unilateral sem dobrar, nao a massa da dobrada. "
        "Neste estudo os quantis exatos usam ainda o truncamento em D=0,5.\n\n"
        "As faixas de 70%/95% sao massa dos escores condicionada a acerto "
        "ou erro. Nao sao intervalos de confianca da acuracia nem limiares "
        "de classificacao. O cruzamento considera as incidencias reais.\n"
        "No grafico de cobertura, a curva verde e P(confiança >= x | acerto) "
        "e a vermelha e P(confiança <= x | erro). Seu encontro nao e o "
        "cruzamento das densidades nem um limiar de decisao.\n"
        "Os ajustes sao descritivos sobre as mesmas previsoes LOSO; "
        "um limiar operacional deve ser validado por vaso reservado.\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(rows)[[
        "cenario", "modelo", "acertos", "erros",
        "mu_distancia_acertos", "mu_distancia_erros",
        "distancia_total_dobrada_acertos", "distancia_total_dobrada_erros",
        "cruzamento_ponderado_incidencia", "sobreposicao_95_dobrada_pp",
    ]].to_string(index=False))
    print(f"Saída: {OUT}")


if __name__ == "__main__":
    main()
