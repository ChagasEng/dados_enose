"""PDF das 31 coletas de teste LOSO do ET, com escalas fixas e média móvel."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from gerar_graficos_revisados_cinco_coletas import moving_average_time, segments


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "loso_balanceado_52486_solo_binario"
OUT = ROOT / "auditoria_tabela_52486" / "graficos_teste"
SERIES = [
    ("MQ2", "MQ-2", (4_000, 22_000), "#2860aa"),
    ("MQ3", "MQ-3", (6_000, 20_000), "#e08b22"),
    ("MQ7", "MQ-7*", (0, 22_000), "#7b8188"),
    ("MQ8", "MQ-8", (2_000, 17_000), "#2b9a65"),
    ("MQ135", "MQ-135", (6_000, 23_500), "#8352a5"),
    ("MQ138", "MQ-138", (4_500, 22_000), "#ca4655"),
    ("Soil_indice_0_1", "Índice solo", (0, 1), "#6c4ba0"),
    ("Temp_C", "Temp. °C", (18, 48), "#a36b22"),
    ("Pres_kPa", "Pressão kPa", (93.45, 93.90), "#32627b"),
]


def make_page(block: pd.DataFrame) -> plt.Figure:
    block = block.sort_values("Tempo")
    x = block.Tempo.to_numpy()
    wrong = block.Classe.ne(block.predicao_mq).to_numpy()
    fig, axes = plt.subplots(10, 1, figsize=(12, 17), sharex=True)
    for ax in axes:
        for section in segments(x):
            ax.fill_between(x[section], 0, 1, where=wrong[section], step="mid",
                            transform=ax.get_xaxis_transform(), color="#eaa1a1", alpha=.22)
        ax.set_xlim(0, 760)
        ax.grid(axis="y", alpha=.15)
        ax.tick_params(labelsize=7)
    for ax, (column, label, limits, color) in zip(axes, SERIES):
        values = block[column].to_numpy(dtype=float)
        smoothed = moving_average_time(x, values)
        assert np.nanmin(values) >= limits[0] and np.nanmax(values) <= limits[1]
        for section in segments(x):
            ax.plot(x[section], values[section], color="#777777", alpha=.25, linewidth=.5)
            ax.plot(x[section], smoothed[section], color=color, linewidth=1.1)
        ax.set_ylim(*limits)
        ax.set_ylabel(label, fontsize=8)
    ax = axes[-1]
    for column, color in (("p1_mq", "#124d80"), ("p1_full", "#db7f28")):
        values = block[column].to_numpy(dtype=float)
        smoothed = moving_average_time(x, values)
        for section in segments(x):
            ax.plot(x[section], values[section], color=color, alpha=.18, linewidth=.5)
            ax.plot(x[section], smoothed[section], color=color, linewidth=1.25)
    ax.axhline(.5, color="#a52323", linestyle="--", linewidth=.9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(classe 1)", fontsize=8)
    ax.set_xlabel("Tempo registrado (s)", fontsize=9)
    fold = int(block.fold.iloc[0])
    vessel = block.Vaso_id.iloc[0]
    label = int(block.Classe.iloc[0])
    fig.suptitle(
        f"Teste LOSO, rodada {fold:02d} | {block.Coleta.iloc[0]}\n"
        f"Vaso {vessel}; classe real {label}; {len(block)-wrong.sum()} acertos, {wrong.sum()} erros ET só MQ",
        fontsize=11, y=.995,
    )
    fig.text(.5, .018,
             "Cinza: bruto; linha colorida: média móvel centrada 10 s; vermelho: erro original ET só MQ. "
             "Azul/laranja no último painel: ET MQ / ET MQ + ambiente. *MQ-7 não usado no ET.",
             ha="center", fontsize=7.5)
    fig.subplots_adjust(left=.13, right=.98, top=.93, bottom=.055, hspace=.15)
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(SRC / "base_balanceada.csv")
    mq = pd.read_csv(SRC / "predicoes_mq_et.csv")
    full = pd.read_csv(SRC / "predicoes_mq_ambiente_et.csv")
    for key in ("linha_balanceada", "Coleta", "Vaso_id", "Classe", "Tempo"):
        assert base[key].equals(mq[key]) and base[key].equals(full[key])
    base["fold"] = mq.fold
    base["predicao_mq"] = mq.predicao
    base["p1_mq"] = mq.probabilidade_classe_1
    base["p1_full"] = full.probabilidade_classe_1
    assert base.groupby("Coleta").fold.nunique().eq(1).all()
    path = OUT / "31_coletas_de_teste_loso_escalas_fixas.pdf"
    page_count = 0
    with PdfPages(path) as pdf:
        for (_, _), block in base.groupby(["fold", "Coleta"], sort=True):
            fig = make_page(block)
            pdf.savefig(fig)
            plt.close(fig)
            page_count += 1
    assert page_count == 31
    print(f"{page_count} páginas: {path}")


if __name__ == "__main__":
    main()
