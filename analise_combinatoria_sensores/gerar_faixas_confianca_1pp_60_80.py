"""Exporta faixas e limiares de 1 pp entre 60% e 80% do ET MQ + ambiente.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/gerar_faixas_confianca_1pp_60_80.py
As probabilidades sao previsoes LOSO salvas; o modelo nao e reajustado.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "loso_55946_ponderado_solo_binario"
OUTPUT = SOURCE / "analise_limiares_probabilidade" / "faixas_1pp_60_80"
N_EXPECTED = 55_946


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(SOURCE / "predicoes_mq_ambiente_et.csv")
    assert len(pred) == N_EXPECTED and pred.Vaso_id.nunique() == 10
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    true = pred.Classe.to_numpy(dtype=int)
    predicted = pred.predicao.to_numpy(dtype=int)
    assert np.isfinite(p1).all() and ((p1 >= 0) & (p1 <= 1)).all()
    assert np.array_equal(predicted, (p1 >= 0.5).astype(int))
    correct = predicted == true
    score = np.maximum(p1, 1 - p1)
    n_correct = int(correct.sum())
    n_error = len(pred) - n_correct
    edges = np.arange(60, 81) / 100
    assert len(edges) == 21 and np.isclose(edges[-1], 0.80)

    bin_rows = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (score >= lower) & (score < upper)
        n = int(in_bin.sum())
        hits = int((in_bin & correct).sum())
        errors = n - hits
        bin_rows.append({
            "faixa": f"{round(lower * 100):d}–{round(upper * 100):d}%",
            "inicio_pct": round(lower * 100),
            "fim_pct_exclusivo": round(upper * 100),
            "leituras": n,
            "acertos": hits,
            "erros": errors,
            "acerto_na_faixa_pct": 100 * hits / n if n else np.nan,
            "erro_na_faixa_pct": 100 * errors / n if n else np.nan,
            "confianca_media_na_faixa_pct": 100 * score[in_bin].mean() if n else np.nan,
            "percentual_dos_acertos_totais": 100 * hits / n_correct,
            "percentual_dos_erros_totais": 100 * errors / n_error,
        })
    bins = pd.DataFrame(bin_rows)

    threshold_rows = []
    for threshold in edges:
        accepted = score >= threshold
        accepted_n = int(accepted.sum())
        hits = int((accepted & correct).sum())
        errors = accepted_n - hits
        rejected = len(pred) - accepted_n
        threshold_rows.append({
            "limiar_pct": round(threshold * 100),
            "classificadas": accepted_n,
            "indeterminadas": rejected,
            "cobertura_pct": 100 * accepted_n / len(pred),
            "acertos_classificados": hits,
            "erros_classificados": errors,
            "acuracia_entre_classificadas_pct": 100 * hits / accepted_n,
            "erro_entre_classificadas_pct": 100 * errors / accepted_n,
            "acertos_rejeitados": n_correct - hits,
            "erros_rejeitados": n_error - errors,
        })
    thresholds = pd.DataFrame(threshold_rows)

    # As faixas de [60%, 80%) particionam exatamente a diferenca entre os cortes.
    assert int(bins.leituras.sum()) == int(thresholds.classificadas.iloc[0] - thresholds.classificadas.iloc[-1])
    assert int(bins.acertos.sum()) == int(thresholds.acertos_classificados.iloc[0] - thresholds.acertos_classificados.iloc[-1])
    assert int(bins.erros.sum()) == int(thresholds.erros_classificados.iloc[0] - thresholds.erros_classificados.iloc[-1])
    assert ((thresholds.classificadas + thresholds.indeterminadas) == len(pred)).all()
    assert ((thresholds.acertos_classificados + thresholds.erros_classificados) == thresholds.classificadas).all()

    # Compara as contagens recalculadas com a curva de limiares ja existente.
    previous = pd.read_csv(SOURCE / "analise_limiares_probabilidade" / "curva_limiares_todos_modelos.csv")
    previous = previous[(previous.cenario == "mq_ambiente") & (previous.modelo == "et")]
    for row in thresholds.itertuples():
        old = previous.loc[np.isclose(previous.limiar, row.limiar_pct / 100)]
        assert len(old) == 1
        assert int(old.classificadas.iloc[0]) == row.classificadas
        assert int(old.erros.iloc[0]) == row.erros_classificados

    bins.to_csv(OUTPUT / "faixas_1pp_60_80.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    thresholds.to_csv(OUTPUT / "limiares_1pp_60_80.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")

    summary = pd.DataFrame([
        ("Fonte", "Previsoes Extra Trees, MQ + ambiente, LOSO por vaso"),
        ("Leituras totais", len(pred)),
        ("Acertos sem rejeicao", n_correct),
        ("Erros sem rejeicao", n_error),
        ("Confianca", "max(P(classe 0), P(classe 1))"),
        ("Faixas", "[inicio, fim): 60-61%, 61-62%, ..., 79-80%"),
        ("Limiar", "Aceita confianca >= limiar; 60%, 61%, ..., 80%"),
        ("Acerto na faixa", "Acertos / leituras naquela faixa"),
        ("Erro entre classificadas", "Erros aceitos / leituras aceitas no corte"),
        ("Nota", "Analise descritiva nas mesmas previsoes LOSO; limiar ainda nao validado em vasos novos"),
    ], columns=["item", "valor"])

    def br_number(value: float, decimals: int = 0) -> str:
        return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    table_rows = [["Sem rejeição", br_number(len(pred)),
                   f"{br_number(100 * n_correct / len(pred), 3)}%", "0", "0"]]
    for row in thresholds.itertuples():
        table_rows.append([
            f"{row.limiar_pct}%",
            br_number(row.classificadas),
            f"{br_number(row.acuracia_entre_classificadas_pct, 3)}%",
            br_number(row.erros_rejeitados),
            br_number(row.acertos_rejeitados),
        ])
    table_columns = ["Limiar", "Leituras classificadas",
                     "Acurácia entre classificadas", "Erros rejeitados", "Acertos rejeitados"]
    professor_table = pd.DataFrame(table_rows, columns=table_columns)
    workbook = OUTPUT / "analise_confianca_1pp_60_80_et_mq_ambiente.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, frame in (("Tabela_professor", professor_table), ("Resumo", summary),
                            ("Faixas_1pp", bins), ("Limiares_1pp", thresholds)):
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="17365D")
                cell.font = Font(bold=True, color="FFFFFF")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.row_dimensions[1].height = 32
            for column in sheet.columns:
                label = column[0].column_letter
                max_length = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
                sheet.column_dimensions[label].width = min(max(max_length + 2, 12), 62)
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.00"

    fig, ax = plt.subplots(figsize=(12.5, 13), layout="constrained")
    fig.patch.set_facecolor("#1e2229")
    ax.set_facecolor("#1e2229")
    ax.axis("off")
    display = ax.table(cellText=table_rows, colLabels=table_columns,
                       cellLoc="center", colLoc="center", loc="center",
                       colWidths=[0.17, 0.21, 0.24, 0.19, 0.19])
    display.auto_set_font_size(False)
    display.set_fontsize(11)
    display.scale(1, 2.05)
    for (row, col), cell in display.get_celld().items():
        cell.set_edgecolor("#515761")
        cell.set_linewidth(0.55)
        cell.get_text().set_color("#f8f9fa")
        if row == 0:
            cell.set_facecolor("#303640")
            cell.get_text().set_fontweight("bold")
        elif row == 12:  # 70%: cabeçalho + sem rejeição + cortes de 60% a 69%.
            cell.set_facecolor("#294c5a")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#22272f" if row % 2 else "#292e37")
    fig.savefig(OUTPUT / "tabela_professor_limiares_1pp_60_80.png", dpi=180,
                facecolor=fig.get_facecolor())
    plt.close(fig)

    x = bins.inicio_pct.to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
    axes[0].bar(x + 0.5, bins.acertos, width=0.85, color="#31688e")
    axes[0].set_ylabel("Acertos na faixa")
    axes[1].bar(x + 0.5, bins.erros, width=0.85, color="#cc4e4e")
    axes[1].set_ylabel("Erros na faixa")
    axes[2].plot(x + 0.5, bins.erro_na_faixa_pct, "o-", color="#8b2e2e")
    axes[2].set_ylabel("Erro na faixa (%)")
    axes[2].set_xlabel("Confiança prevista — faixas de 1 ponto percentual")
    axes[2].set_xticks(np.arange(60, 81, 1))
    axes[2].set_xlim(60, 80)
    for ax in axes:
        ax.axvline(70, color="#333333", linestyle="--", linewidth=1)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Extra Trees (MQ + ambiente): acertos e erros por faixa de 1 pp")
    fig.savefig(OUTPUT / "faixas_1pp_60_80.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    axes[0].plot(thresholds.limiar_pct, thresholds.cobertura_pct, "o-", color="#31688e")
    axes[0].set_ylabel("Cobertura (%)")
    axes[1].plot(thresholds.limiar_pct, thresholds.erro_entre_classificadas_pct, "o-", color="#cc4e4e")
    axes[1].set_ylabel("Erro entre classificadas (%)")
    axes[1].set_xlabel("Limiar de confiança (%)")
    axes[1].set_xticks(np.arange(60, 81, 1))
    for ax in axes:
        ax.axvline(70, color="#333333", linestyle="--", linewidth=1)
        ax.grid(alpha=0.2)
    fig.suptitle("Extra Trees (MQ + ambiente): efeito do limiar em passos de 1 pp")
    fig.savefig(OUTPUT / "limiares_1pp_60_80.png", dpi=180)
    plt.close(fig)
    print(workbook)
    print("Faixas:", len(bins), "Cortes:", len(thresholds))
    print(thresholds.loc[thresholds.limiar_pct.isin([60, 65, 70, 75, 80])].to_string(index=False))


if __name__ == "__main__":
    main()
