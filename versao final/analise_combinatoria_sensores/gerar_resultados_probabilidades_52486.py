"""Analise de abstencao das previsoes LOSO da base balanceada com solo binario.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/gerar_resultados_probabilidades_52486.py
Aplica cortes as previsoes salvas; nao retreina nem calibra o modelo.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent / "loso_balanceado_52486_solo_binario"
SOURCE = BASE / "predicoes_mq_ambiente_et.csv"
OUT = BASE / "analise_probabilidades_068"
LABELS = {0: "inoculado", 1: "controle"}
THRESHOLD = 0.68


def counts(score: np.ndarray, correct: np.ndarray, threshold: float) -> dict:
    accepted = score >= threshold
    n = len(score)
    emitted = int(accepted.sum())
    hits = int((accepted & correct).sum())
    errors = int((accepted & ~correct).sum())
    lost = int((~accepted & correct).sum())
    prevented = int((~accepted & ~correct).sum())
    assert emitted == hits + errors
    assert n == emitted + lost + prevented
    return {
        "limiar": threshold,
        "leituras": n,
        "decisoes_emitidas": emitted,
        "acertos_aceitos": hits,
        "erros_aceitos": errors,
        "indeterminadas": lost + prevented,
        "acertos_abstidos": lost,
        "erros_abstidos": prevented,
        "cobertura_pct": 100 * emitted / n,
        "erro_entre_decisoes_pct": 100 * errors / emitted,
    }


def main() -> None:
    pred = pd.read_csv(SOURCE)
    assert len(pred) == 52_486
    assert pred.linha_balanceada.is_unique
    assert pred.Vaso_id.nunique() == 10 and pred.Coleta.nunique() == 31
    assert pred.Classe.value_counts().to_dict() == {0: 26_243, 1: 26_243}
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((p1 >= 0) & (p1 <= 1)).all()
    assert np.array_equal(pred.predicao.to_numpy(), (p1 >= 0.5).astype(int))
    score = np.maximum(p1, 1 - p1)
    correct = pred.predicao.eq(pred.Classe).to_numpy()
    assert int(correct.sum()) == 50_539

    thresholds = sorted(set([x / 100 for x in range(50, 81)] + [0.681]))
    table = pd.DataFrame([counts(score, correct, t) for t in thresholds])
    main_row = table.loc[table.limiar.eq(THRESHOLD)].iloc[0]
    assert tuple(main_row[["acertos_aceitos", "erros_aceitos",
                           "acertos_abstidos", "erros_abstidos"]].astype(int)) == (
        42_761, 218, 7_778, 1_729
    )

    accepted = score >= THRESHOLD
    detail = pred.copy()
    detail["escore_maximo"] = score
    detail["classe_real"] = detail.Classe.map(LABELS)
    detail["decisao"] = np.where(accepted, detail.predicao.map(LABELS), "indeterminado")
    detail["resultado"] = np.select(
        [accepted & correct, accepted & ~correct, ~accepted & correct, ~accepted & ~correct],
        ["acerto_aceito", "erro_aceito", "acerto_abstido", "erro_abstido"],
        default="invalido",
    )
    assert not detail.resultado.eq("invalido").any()
    matrix = pd.crosstab(detail.classe_real, detail.decisao).reindex(
        index=["inoculado", "controle"],
        columns=["inoculado", "controle", "indeterminado"],
        fill_value=0,
    )
    assert matrix.to_numpy().tolist() == [[21_074, 136, 5_033], [82, 21_687, 4_474]]
    by_pot = pd.crosstab([detail.Vaso_id, detail.classe_real], detail.resultado)
    by_pot = by_pot.reindex(
        columns=["acerto_aceito", "erro_aceito", "acerto_abstido", "erro_abstido"],
        fill_value=0,
    ).reset_index()
    by_pot["leituras"] = by_pot.iloc[:, 2:6].sum(axis=1)
    assert by_pot.leituras.sum() == len(pred)

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "limiares_50_80.csv", index=False)
    matrix.to_csv(OUT / "matriz_tres_saidas_068.csv")
    by_pot.to_csv(OUT / "resultados_por_vaso_068.csv", index=False)
    detail.to_csv(OUT / "decisoes_por_leitura_068.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    grid = table.loc[table.limiar.mul(100).round().eq(table.limiar.mul(100))]
    x = 100 * grid.limiar.to_numpy()
    axes[0].plot(x, grid.erro_entre_decisoes_pct, "o-", ms=3, color="#bd453e")
    axes[0].axhline(.5, ls="--", lw=1, color="#6a4a9c", label="Meta de 0,5%")
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Erro entre decisões (%)")
    axes[1].plot(x, grid.cobertura_pct, "o-", ms=3, color="#246c9b")
    axes[1].set_ylabel("Cobertura (%)")
    axes[1].set_xlabel("Limiar do escore máximo (%)")
    for ax in axes:
        ax.axvline(68, ls=":", lw=1.3, color="#287a53")
        ax.grid(alpha=.2)
        ax.set_xlim(50, 80)
    fig.suptitle("Extra Trees | 52.486 leituras balanceadas | LOSO por vaso")
    fig.savefig(OUT / "erro_cobertura_por_limiar.png", dpi=180)
    fig.savefig(OUT / "erro_cobertura_por_limiar.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(3), ["Inoculado", "Controle", "Indeterminado"])
    ax.set_yticks(range(2), ["Inoculado", "Controle"])
    ax.set_xlabel("Decisão emitida")
    ax.set_ylabel("Grupo experimental")
    ax.set_title("Três saídas no corte de 68% | 52.486 leituras balanceadas")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, f"{values[i, j]:,}".replace(",", "."),
                    ha="center", va="center",
                    color="white" if values[i, j] > values.max() / 2 else "black")
    fig.colorbar(image, ax=ax, label="Leituras")
    fig.savefig(OUT / "matriz_tres_saidas_068.png", dpi=180)
    fig.savefig(OUT / "matriz_tres_saidas_068.pdf")
    plt.close(fig)

    print(table.loc[table.limiar.isin([.5, .66, .68, .681, .69, .7])].to_string(index=False))
    print(matrix.to_string())
    print("Saída:", OUT)


if __name__ == "__main__":
    main()
