"""Distribuicao de confianca, incidencia de erros e curvas de limiar LOSO.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/analisar_distribuicao_confianca_loso.py
As probabilidades sao previsoes LOSO ja salvas; nenhum modelo e reajustado.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, skew


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loso_55946_ponderado_solo_binario"
OUT = SOURCE / "analise_limiares_probabilidade"
SCENARIOS = ("mq", "mq_ambiente")
MODELS = ("et", "rf", "tcn", "mlp", "knn", "ensemble")
THRESHOLDS = np.round(np.arange(0.50, 1.00, 0.01), 2)
BIN_EDGES = np.linspace(0.50, 1.00, 11)
N_READINGS = 55_946


def analyze_one(scenario: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pred = pd.read_csv(SOURCE / f"predicoes_{scenario}_{model}.csv")
    assert len(pred) == N_READINGS and pred.Vaso_id.nunique() == 10
    assert pred.linha_filtrada.equals(pd.Series(np.arange(N_READINGS)))
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((0 <= p1) & (p1 <= 1)).all()
    y = pred.Classe.to_numpy()
    assert set(y) == {0, 1}
    correct = (p1 >= 0.5) == y
    assert np.array_equal(correct, pred.predicao.to_numpy() == y)
    confidence = np.maximum(p1, 1 - p1)

    bins = []
    for i in range(len(BIN_EDGES) - 1):
        lo, hi = BIN_EDGES[i], BIN_EDGES[i + 1]
        inside = (confidence >= lo) & (confidence < hi if i < 9 else confidence <= hi)
        n = int(inside.sum())
        errors = int((inside & ~correct).sum())
        bins.append({
            "cenario": scenario, "modelo": model, "limite_inferior": lo,
            "limite_superior": hi, "leituras": n, "acertos": n - errors,
            "erros": errors, "confianca_media": float(confidence[inside].mean()) if n else np.nan,
            "acuracia_observada": (n - errors) / n if n else np.nan,
            "taxa_erro_observada": errors / n if n else np.nan,
            "incidencia_erros_total": errors / N_READINGS,
        })
    bin_table = pd.DataFrame(bins)
    assert bin_table.leituras.sum() == N_READINGS
    assert bin_table.erros.sum() == (~correct).sum()

    thresholds = []
    for t in THRESHOLDS:
        accepted = confidence >= t
        n = int(accepted.sum())
        errors = int((accepted & ~correct).sum())
        thresholds.append({
            "cenario": scenario, "modelo": model, "limiar": t,
            "leituras": N_READINGS, "classificadas": n,
            "indeterminadas": N_READINGS - n,
            "acertos": n - errors, "erros": errors,
            "classificadas_grupo_0_inoculado": int((accepted & (y == 0)).sum()),
            "classificadas_grupo_1_controle": int((accepted & (y == 1)).sum()),
            "erros_grupo_0_predito_controle": int((accepted & (y == 0) & ~correct).sum()),
            "erros_grupo_1_predito_inoculado": int((accepted & (y == 1) & ~correct).sum()),
            "indeterminadas_grupo_0_inoculado": int((~accepted & (y == 0)).sum()),
            "indeterminadas_grupo_1_controle": int((~accepted & (y == 1)).sum()),
            "cobertura": n / N_READINGS,
            "taxa_erro_entre_classificadas": errors / n if n else np.nan,
            "acuracia_entre_classificadas": 1 - errors / n if n else np.nan,
            "erros_rejeitados": int((~accepted & ~correct).sum()),
            "acertos_rejeitados": int((~accepted & correct).sum()),
        })
    threshold_table = pd.DataFrame(thresholds)
    assert len(threshold_table) == 50
    assert (threshold_table.classificadas + threshold_table.indeterminadas == N_READINGS).all()
    assert (threshold_table.acertos + threshold_table.erros == threshold_table.classificadas).all()
    assert (threshold_table.erros_grupo_0_predito_controle +
            threshold_table.erros_grupo_1_predito_inoculado == threshold_table.erros).all()

    def normal_outside(values: np.ndarray) -> float:
        mu, sigma = values.mean(), values.std(ddof=1)
        return float(norm.cdf(0.5, mu, sigma) + norm.sf(1, mu, sigma))

    wrong = confidence[~correct]
    right = confidence[correct]
    ece = float((bin_table.leituras / N_READINGS *
                 (bin_table.acuracia_observada - bin_table.confianca_media).abs()).sum())
    summary = {
        "cenario": scenario, "modelo": model, "leituras": N_READINGS,
        "acertos_sem_rejeicao": int(correct.sum()),
        "erros_sem_rejeicao": int((~correct).sum()),
        "confianca_mediana_acertos": float(np.median(right)),
        "confianca_mediana_erros": float(np.median(wrong)),
        "confianca_maxima_erro": float(wrong.max()),
        "ece_10_faixas_descritivo": ece,
        "assimetria_confianca_acertos": float(skew(right)),
        "assimetria_confianca_erros": float(skew(wrong)),
        "massa_normal_ajustada_fora_50_100_acertos": normal_outside(right),
        "massa_normal_ajustada_fora_50_100_erros": normal_outside(wrong),
    }
    for cap, suffix in ((0.01, "1pct"), (0.005, "0_5pct")):
        eligible = threshold_table.loc[
            (threshold_table.classificadas > 0) &
            (threshold_table.taxa_erro_entre_classificadas <= cap)
        ]
        best = eligible.iloc[0] if len(eligible) else None
        summary[f"menor_limiar_observado_erro_ate_{suffix}"] = (
            float(best.limiar) if best is not None else np.nan
        )
        summary[f"cobertura_nesse_limiar_{suffix}"] = (
            float(best.cobertura) if best is not None else np.nan
        )
        summary[f"classificadas_nesse_limiar_{suffix}"] = (
            int(best.classificadas) if best is not None else np.nan
        )
        summary[f"erros_nesse_limiar_{suffix}"] = (
            int(best.erros) if best is not None else np.nan
        )
    return bin_table, threshold_table, summary


def bootstrap_et() -> pd.DataFrame:
    pred = pd.read_csv(SOURCE / "predicoes_mq_ambiente_et.csv")
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    confidence = np.maximum(p1, 1 - p1)
    wrong = (p1 >= 0.5) != pred.Classe.to_numpy()
    pots = pred.Vaso_id.to_numpy()
    unique_pots = sorted(set(pots))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(unique_pots), size=(10_000, len(unique_pots)))
    rows = []
    for t in (0.65, 0.70, 0.75):
        accepted = confidence >= t
        n_by_pot = np.array([np.sum(pots == pot) for pot in unique_pots])
        accepted_by_pot = np.array([np.sum((pots == pot) & accepted) for pot in unique_pots])
        errors_by_pot = np.array([np.sum((pots == pot) & accepted & wrong) for pot in unique_pots])
        n_boot = n_by_pot[draws].sum(axis=1)
        accepted_boot = accepted_by_pot[draws].sum(axis=1)
        errors_boot = errors_by_pot[draws].sum(axis=1)
        coverage = accepted_boot / n_boot
        risk = errors_boot / accepted_boot
        rows.append({
            "limiar": t, "vasos": len(unique_pots), "reamostragens": len(draws),
            "cobertura_p2_5": float(np.quantile(coverage, 0.025)),
            "cobertura_p97_5": float(np.quantile(coverage, 0.975)),
            "taxa_erro_p2_5": float(np.quantile(risk, 0.025)),
            "taxa_erro_p97_5": float(np.quantile(risk, 0.975)),
        })
    return pd.DataFrame(rows)


def plot_et(bins: pd.DataFrame, thresholds: pd.DataFrame) -> None:
    b = bins[(bins.cenario == "mq_ambiente") & (bins.modelo == "et")]
    t = thresholds[(thresholds.cenario == "mq_ambiente") & (thresholds.modelo == "et")]
    centers = (b.limite_inferior.to_numpy() + b.limite_superior.to_numpy()) / 2
    width = 0.05
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    axes[0].bar(centers, b.acertos, width=width * 0.9, color="#2d7d5b", label="Acertos")
    axes[0].bar(centers, b.erros, bottom=b.acertos, width=width * 0.9,
                color="#bc4b51", label="Erros")
    axes[0].set(xlabel="Confiança máxima", ylabel="Número de leituras",
                title="Incidência por faixa")
    axes[0].legend(frameon=False)
    axes[1].bar(centers, 100 * b.taxa_erro_observada, width=width * 0.9,
                color="#bc4b51")
    axes[1].set(xlabel="Confiança máxima", ylabel="Erros na faixa (%)",
                title="Frequência observada de erro")
    for _, row in b.iterrows():
        if row.leituras:
            x = (row.limite_inferior + row.limite_superior) / 2
            axes[1].annotate(f"n={int(row.leituras):,}".replace(",", "."),
                             (x, 100 * row.taxa_erro_observada), xytext=(0, 4),
                             textcoords="offset points", ha="center", fontsize=7,
                             rotation=45)
    axes[2].plot(100 * t.cobertura, 100 * t.taxa_erro_entre_classificadas,
                 color="#2b5c9a", linewidth=2)
    for threshold, color in ((0.65, "#d0872c"), (0.70, "#bc4b51"), (0.75, "#654a8f")):
        row = t.loc[np.isclose(t.limiar, threshold)].iloc[0]
        axes[2].scatter(100 * row.cobertura,
                        100 * row.taxa_erro_entre_classificadas,
                        color=color, s=45, zorder=3,
                        label=f"{threshold:.0%}")
    axes[2].set(xlabel="Cobertura (%)", ylabel="Erros entre decisões (%)",
                title="Troca entre cobertura e erro")
    axes[2].legend(title="Limiar", frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle("Extra Trees | MQ + ambiente | 55.946 leituras, 10 vasos LOSO", fontsize=12)
    fig.savefig(OUT / "distribuicao_e_limiares_et_mq_ambiente.png", dpi=220)
    fig.savefig(OUT / "distribuicao_e_limiares_et_mq_ambiente.pdf")
    plt.close(fig)


def plot_simple_et(bins: pd.DataFrame) -> None:
    source = bins[(bins.cenario == "mq_ambiente") & (bins.modelo == "et")]
    rows = []
    for i in range(0, 10, 2):
        block = source.iloc[i:i + 2]
        n = int(block.leituras.sum())
        right = int(block.acertos.sum())
        wrong = int(block.erros.sum())
        rows.append({
            "faixa": f"{int(100 * block.limite_inferior.iloc[0])}-{int(100 * block.limite_superior.iloc[-1])}%",
            "leituras": n, "acertos": right, "erros": wrong,
            "acerto_observado": right / n,
            "erro_observado": wrong / n,
        })
    simple = pd.DataFrame(rows)
    assert simple.leituras.sum() == N_READINGS
    assert simple.erros.sum() == 2_008
    simple.to_csv(OUT / "tabela_simples_por_faixa_et_mq_ambiente.csv", index=False)

    positions = np.arange(len(simple))
    fig, ax = plt.subplots(figsize=(10, 5.7), constrained_layout=True)
    ax.axvspan(-0.5, 1.5, color="#f2f2f2", zorder=0)
    ax.bar(positions, 100 * simple.acerto_observado, width=0.72,
           color="#358468", label="Acertou")
    ax.bar(positions, 100 * simple.erro_observado,
           bottom=100 * simple.acerto_observado, width=0.72,
           color="#be4c55", label="Errou")
    for i, row in simple.iterrows():
        ax.text(i, -9, f"{row.leituras:,.0f} leituras".replace(",", "."),
                ha="center", va="top", fontsize=10)
        ax.text(i, 101.5, f"{100 * row.erro_observado:.1f}% erros",
                ha="center", va="bottom", fontsize=10, color="#8f3038")
    ax.axvline(1.5, color="#2e5f98", linewidth=2, linestyle="--")
    ax.text(1.58, 8, "Limiar de 70%\n(decisões à direita)",
            color="#2e5f98", fontsize=10, va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9,
                  "boxstyle": "round,pad=0.35"})
    ax.set_xticks(positions, simple.faixa)
    ax.set_ylim(-12, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("Confiança informada pelo modelo")
    ax.set_ylabel("Resultado real dentro da faixa")
    ax.set_title("Em cada faixa de confiança, quantas leituras o modelo acertou?\n"
                 "Extra Trees com MQ + ambiente · LOSO por vaso", fontsize=13)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "grafico_simples_acertos_erros_por_confianca.png", dpi=220)
    fig.savefig(OUT / "grafico_simples_acertos_erros_por_confianca.pdf")
    plt.close(fig)


def plot_all(thresholds: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    for ax, scenario, title in zip(axes, SCENARIOS, ("Só MQ", "MQ + ambiente")):
        for model in MODELS:
            data = thresholds[(thresholds.cenario == scenario) &
                              (thresholds.modelo == model) &
                              (thresholds.classificadas > 0)]
            line, = ax.plot(100 * data.cobertura,
                            100 * data.taxa_erro_entre_classificadas,
                            linewidth=1.7, label=model.upper())
            at_70 = data.loc[np.isclose(data.limiar, 0.70)].iloc[0]
            ax.scatter(100 * at_70.cobertura,
                       100 * at_70.taxa_erro_entre_classificadas,
                       s=18, color=line.get_color())
        ax.set(xlabel="Cobertura (%)", title=title)
        ax.grid(alpha=0.2)
        ax.legend(title="Modelo; ponto = 70%", fontsize=8, frameon=False)
    axes[0].set_ylabel("Erros entre decisões (%)")
    fig.suptitle("Curvas empíricas de rejeição no LOSO ponderado", fontsize=12)
    fig.savefig(OUT / "curvas_cobertura_erro_todos_modelos.png", dpi=220)
    fig.savefig(OUT / "curvas_cobertura_erro_todos_modelos.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bin_parts, threshold_parts, summaries = [], [], []
    for scenario in SCENARIOS:
        for model in MODELS:
            bins, thresholds, summary = analyze_one(scenario, model)
            bin_parts.append(bins)
            threshold_parts.append(thresholds)
            summaries.append(summary)
    bins = pd.concat(bin_parts, ignore_index=True)
    thresholds = pd.concat(threshold_parts, ignore_index=True)
    summary = pd.DataFrame(summaries)
    bins.to_csv(OUT / "faixas_confianca_acertos_erros.csv", index=False)
    thresholds.to_csv(OUT / "curva_limiares_todos_modelos.csv", index=False)
    summary.to_csv(OUT / "resumo_distribuicoes_e_limiares.csv", index=False)
    at_70 = thresholds.loc[np.isclose(thresholds.limiar, 0.70), [
        "cenario", "modelo", "leituras", "classificadas", "indeterminadas",
        "acertos", "erros", "cobertura", "taxa_erro_entre_classificadas",
    ]].copy()
    at_70 = at_70.rename(columns={col: f"{col}_limiar_70"
                                  for col in at_70.columns if col not in ("cenario", "modelo", "leituras")})
    compact = at_70.merge(summary[[
        "cenario", "modelo", "menor_limiar_observado_erro_ate_1pct",
        "classificadas_nesse_limiar_1pct", "cobertura_nesse_limiar_1pct",
    ]], on=["cenario", "modelo"], validate="one_to_one")
    assert len(compact) == 12
    compact.to_csv(OUT / "tabela_todos_modelos_limiar_70_e_meta_1pct.csv", index=False)
    bootstrap_et().to_csv(OUT / "bootstrap_por_vaso_et_mq_ambiente.csv", index=False)
    plot_et(bins, thresholds)
    plot_simple_et(bins)
    plot_all(thresholds)
    (OUT / "LEIA-ME.txt").write_text(
        """DISTRIBUICAO DE CONFIANCA E ESCOLHA EXPLORATORIA DE LIMIAR

Fonte: previsoes LOSO por vaso da base de 55.946 leituras. Classe 0 =
grupo inoculado; classe 1 = controle. Os modelos usaram pesos de classe
calculados em cada fold de treino. Nenhum modelo foi reajustado aqui.

Confianca = max(P(classe 0), P(classe 1)), sempre entre 0,5 e 1.
Uma leitura e classificada quando confianca >= limiar; caso contrario,
fica indeterminada. Nas faixas de confianca, a taxa empirica de erro e
numero de erros / numero de leituras na faixa. Na curva de limiares,
erro entre decisoes = erros aceitos / leituras aceitas. Portanto,
contagens e frequencias entram juntas na avaliacao, sem supor uma
distribuicao normal. Uma normal ajustada a confianca colocaria massa
de probabilidade fora do intervalo fisicamente possivel [0,5, 1].

faixas_confianca_acertos_erros.csv: acertos/erros e taxa de erro em dez
faixas de 5 pontos percentuais para cada modelo e cenario.
curva_limiares_todos_modelos.csv: contagens, cobertura, taxa de erro,
erros por grupo experimental e leituras indeterminadas por grupo
para limiares de 50% a 99%, em passos de 1 ponto percentual.
resumo_distribuicoes_e_limiares.csv: medianas, erro de calibracao em dez
faixas (ECE descritivo) e menor limiar observado que alcancou ate 1%
ou 0,5% de erro entre decisoes, com a cobertura correspondente.
tabela_todos_modelos_limiar_70_e_meta_1pct.csv: tabela compacta dos seis
classificadores com limiar 70% e, como EXEMPLO DE CRITERIO, o menor
limiar observado que atingiu ate 1% de erro entre decisoes.
bootstrap_por_vaso_et_mq_ambiente.csv: reamostragem de dez vasos para
mostrar variacao das metricas nos limiares de 65%, 70% e 75%.
Os PNG/PDF mostram distribuicoes e curvas de cobertura versus erro.
grafico_simples_acertos_erros_por_confianca.png/pdf e sua tabela CSV
resumem o Extra Trees com MQ + ambiente em cinco faixas de 10 pontos
percentuais. A taxa observada de acerto em cada faixa nao e a mesma
coisa que uma probabilidade calibrada de acerto para um caso novo.

ATENCAO: os limiares candidatos foram escolhidos olhando as mesmas
previsoes LOSO usadas para calcular o desempenho. Sao exploratorios,
nao estimativas independentes de desempenho de um limiar ja fixado.
Nao existe limiar unico "melhor" sem especificar o custo de um erro
versus o custo de uma leitura indeterminada. Uma funcao explicita e
L(t) = custo_falso_controle * erros_grupo_0_predito_controle(t)
     + custo_falso_inoculado * erros_grupo_1_predito_inoculado(t)
     + custo_indeterminada * indeterminadas(t).
Os valores desses custos devem ser definidos pelo objetivo do estudo.
As probabilidades nao foram calibradas. Para definir um limiar
operacional, e necessario escolher um custo aceitavel de erro versus
indeterminacao e ajustar calibracao/limiar apenas nos vasos de treino
de cada rodada externa, ou testar em vasos novos. As leituras de cada
vaso sao correlacionadas; o bootstrap por vaso tambem e descritivo e
nao prova generalizacao para uma populacao maior.
""",
        encoding="utf-8",
    )
    print(summary[["cenario", "modelo", "erros_sem_rejeicao",
                   "confianca_mediana_acertos", "confianca_mediana_erros",
                   "menor_limiar_observado_erro_ate_1pct",
                   "cobertura_nesse_limiar_1pct"]].to_string(index=False))
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
