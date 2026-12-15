"""Reclassifica as previsoes LOSO do Extra Trees ponderado no corte de 68%.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/gerar_resultados_limiar_068.py
O modelo nao e treinado novamente: o corte e aplicado as previsoes salvas.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent / "loso_55946_ponderado_solo_binario"
SOURCE = BASE / "predicoes_mq_ambiente_et.csv"
OUT = BASE / "rejeicao_limiar_068"
THRESHOLD = 0.68
CLASSES = {0: "inoculado", 1: "controle"}
DECISIONS = ("inoculado", "controle", "indeterminado")
OUTCOMES = ("acerto_aceito", "erro_aceito", "acerto_abstido", "erro_abstido")


def summarize(pred: pd.DataFrame, threshold: float) -> dict:
    score = pred.confianca_maxima.to_numpy()
    correct = pred.predicao.eq(pred.Classe).to_numpy()
    accepted = score >= threshold
    counts = {
        "limiar": threshold,
        "leituras": len(pred),
        "aceitas": int(accepted.sum()),
        "acertos_aceitos": int((accepted & correct).sum()),
        "erros_aceitos": int((accepted & ~correct).sum()),
        "indeterminadas": int((~accepted).sum()),
        "acertos_abstidos": int((~accepted & correct).sum()),
        "erros_abstidos": int((~accepted & ~correct).sum()),
    }
    counts["cobertura_pct"] = 100 * counts["aceitas"] / counts["leituras"]
    counts["erro_entre_aceitas_pct"] = (
        100 * counts["erros_aceitos"] / counts["aceitas"]
    )
    assert counts["aceitas"] + counts["indeterminadas"] == len(pred)
    assert counts["acertos_aceitos"] + counts["erros_aceitos"] == counts["aceitas"]
    assert counts["acertos_abstidos"] + counts["erros_abstidos"] == counts["indeterminadas"]
    return counts


def main() -> None:
    pred = pd.read_csv(SOURCE)
    assert len(pred) == 55_946 and pred.linha_filtrada.is_unique
    assert pred.Vaso_id.nunique() == 10 and pred.Coleta.nunique() == 31
    assert set(pred.Classe) == set(CLASSES)
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((p1 >= 0) & (p1 <= 1)).all()
    assert np.array_equal(pred.predicao.to_numpy(), (p1 >= 0.5).astype(int))
    pred["confianca_maxima"] = np.maximum(p1, 1 - p1)
    correct = pred.predicao.eq(pred.Classe).to_numpy()
    accepted = pred.confianca_maxima.to_numpy() >= THRESHOLD

    detail = pred.copy()
    detail["classe_real"] = detail.Classe.map(CLASSES)
    detail["decisao"] = np.where(accepted, detail.predicao.map(CLASSES), "indeterminado")
    detail["resultado"] = np.select(
        [accepted & correct, accepted & ~correct, ~accepted & correct, ~accepted & ~correct],
        OUTCOMES,
        default="invalido",
    )
    assert detail.resultado.isin(OUTCOMES).all()

    matrix = pd.crosstab(detail.classe_real, detail.decisao)
    matrix = matrix.reindex(index=["inoculado", "controle"], columns=DECISIONS, fill_value=0)
    assert matrix.to_numpy().sum() == len(detail)
    assert matrix.loc["inoculado", "controle"] == 178
    assert matrix.loc["controle", "inoculado"] == 57

    by_pot = pd.crosstab([detail.Vaso_id, detail.classe_real], detail.resultado)
    by_pot = by_pot.reindex(columns=OUTCOMES, fill_value=0).reset_index()
    by_pot["leituras"] = by_pot[list(OUTCOMES)].sum(axis=1)
    by_pot["aceitas"] = by_pot.acerto_aceito + by_pot.erro_aceito
    by_pot["indeterminadas"] = by_pot.acerto_abstido + by_pot.erro_abstido
    by_pot["cobertura_pct"] = 100 * by_pot.aceitas / by_pot.leituras

    comparison = pd.DataFrame(
        [summarize(pred, t) for t in (0.50, 0.65, 0.68, 0.681, 0.69, 0.71)]
    )
    main_row = comparison.loc[comparison.limiar.eq(THRESHOLD)].iloc[0]
    assert tuple(main_row[["acertos_aceitos", "erros_aceitos", "acertos_abstidos", "erros_abstidos"]].astype(int)) == (46_603, 235, 7_335, 1_773)

    OUT.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT / "decisoes_por_leitura.csv", index=False)
    matrix.to_csv(OUT / "matriz_tres_saidas.csv")
    by_pot.to_csv(OUT / "resultados_por_vaso.csv", index=False)
    comparison.to_csv(OUT / "comparacao_limiares.csv", index=False)

    model_rows = []
    for scenario in ("mq", "mq_ambiente"):
        for model in ("et", "rf", "tcn", "mlp", "knn", "ensemble"):
            current = pd.read_csv(BASE / f"predicoes_{scenario}_{model}.csv")
            assert current.linha_filtrada.equals(pred.linha_filtrada)
            assert current.Classe.equals(pred.Classe)
            current_p1 = current.probabilidade_classe_1.to_numpy(dtype=float)
            assert np.isfinite(current_p1).all() and ((current_p1 >= 0) & (current_p1 <= 1)).all()
            assert np.array_equal(current.predicao.to_numpy(), (current_p1 >= 0.5).astype(int))
            current["confianca_maxima"] = np.maximum(current_p1, 1 - current_p1)
            model_rows.append({"cenario": scenario, "modelo": model,
                               **summarize(current, THRESHOLD)})
    all_models = pd.DataFrame(model_rows)
    assert len(all_models) == 12
    et_row = all_models.loc[(all_models.cenario == "mq_ambiente") &
                            (all_models.modelo == "et")].iloc[0]
    assert int(et_row.acertos_aceitos) == 46_603
    all_models.to_csv(OUT / "resumo_12_modelos.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 2.4), layout="constrained")
    for left, width, color, label in (
        (0, .32, "#287a53", "Inoculado"),
        (.32, .36, "#9aa5ac", "Indeterminado"),
        (.68, .32, "#246c9b", "Controle"),
    ):
        ax.barh(0, width, left=left, height=.5, color=color)
        ax.text(left + width / 2, 0, label, ha="center", va="center", color="white",
                fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-.4, .4)
    ax.set_yticks([])
    ax.set_xticks([0, .32, .5, .68, 1], ["0", "0,32", "0,50", "0,68", "1"])
    ax.set_xlabel("Escore emitido para a classe controle: P(1)")
    ax.set_title("Regra de três saídas no corte de 68%")
    fig.savefig(OUT / "regra_decisao_068.png", dpi=180)
    fig.savefig(OUT / "regra_decisao_068.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(3), ["Inoculado", "Controle", "Indeterminado"])
    ax.set_yticks(range(2), ["Inoculado", "Controle"])
    ax.set_xlabel("Decisão emitida")
    ax.set_ylabel("Grupo experimental")
    ax.set_title("Extra Trees ponderado | LOSO por vaso | corte de 68%")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, f"{values[i, j]:,}".replace(",", "."), ha="center", va="center",
                    color="white" if values[i, j] > values.max() / 2 else "black")
    fig.colorbar(image, ax=ax, label="Leituras")
    fig.savefig(OUT / "matriz_tres_saidas.png", dpi=180)
    fig.savefig(OUT / "matriz_tres_saidas.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    selected = comparison.loc[comparison.limiar.isin((0.65, 0.68, 0.69, 0.71))]
    x = np.arange(len(selected))
    bottom = np.zeros(len(selected))
    colors = ("#287a53", "#c94b45", "#9aa5ac", "#e3a84b")
    labels = ("Acerto aceito", "Erro aceito", "Acerto abstido", "Erro abstido")
    for outcome, label, color in zip(("acertos_aceitos", "erros_aceitos", "acertos_abstidos", "erros_abstidos"), labels, colors):
        heights = selected[outcome].to_numpy() / selected.leituras.to_numpy() * 100
        ax.bar(x, heights, bottom=bottom, label=label, color=color)
        bottom += heights
    ax.set_xticks(x, [f"{100*t:g}%" for t in selected.limiar])
    ax.set_ylabel("Percentual das 55.946 leituras")
    ax.set_xlabel("Limiar do escore máximo")
    ax.set_ylim(0, 100)
    ax.legend(ncol=2, frameon=False, loc="upper center")
    ax.set_title("Consequência do limiar: decisões e abstenções")
    fig.savefig(OUT / "destino_leituras_por_limiar.png", dpi=180)
    fig.savefig(OUT / "destino_leituras_por_limiar.pdf")
    plt.close(fig)

    labels = [f"{'I' if cl == 'inoculado' else 'C'}{pot.rsplit('_', 1)[-1]}"
              for pot, cl in zip(by_pot.Vaso_id, by_pot.classe_real)]
    y = np.arange(len(by_pot))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    axes[0].barh(y, by_pot.erro_aceito, color="#c94b45")
    axes[0].set_xlabel("Erros aceitos")
    axes[1].barh(y, by_pot.indeterminadas, color="#9aa5ac")
    axes[1].set_xlabel("Leituras indeterminadas")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Resultados por vaso no corte de 68% | I: inoculado; C: controle")
    fig.savefig(OUT / "erros_indeterminadas_por_vaso.png", dpi=180)
    fig.savefig(OUT / "erros_indeterminadas_por_vaso.pdf")
    plt.close(fig)

    print(comparison.to_string(index=False))
    print(matrix.to_string())
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
