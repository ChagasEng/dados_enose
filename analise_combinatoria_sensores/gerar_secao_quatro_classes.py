"""Gera tabelas LaTeX e texto da comparacao LOSO de quatro classes."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "quatro_classes_52486"
RESULTS = OUT / "resultados_todos_loso"
MODEL_NAMES = {
    "et": "Extra Trees",
    "rf": "Random Forest",
    "tcn": "TCN",
    "mlp": "MLP (ANN)",
    "knn": "k-NN",
    "ensemble": "Ensemble",
}
CLASS_NAMES = {
    0: "saudável seco",
    1: "saudável molhado",
    2: "infectado seco",
    3: "infectado molhado",
}


def pct(value: float) -> str:
    return f"{100 * value:.2f}".replace(".", ",")


def integer(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def global_table(summary: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Comparação exploratória por leitura dos seis classificadores na validação LOSO por vaso com quatro classes e 52.486 leituras. As classes são: 0 = saudável seco; 1 = saudável molhado; 2 = infectado seco; 3 = infectado molhado. A base original tinha 26.243 leituras em cada grupo binário, mas as quatro subclasses têm tamanhos diferentes.}",
        r"\label{tab:loso_modelos_4classes}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Modelo & Acurácia (\%) & Acurácia bal. (\%) & Recall macro (\%) & F1 macro (\%) \\",
        r"\midrule",
    ]
    for scenario, title in (
        ("mq", "Cinco sensores MQ"),
        ("mq_ambiente", "Cinco sensores MQ + solo binário, temperatura e pressão"),
    ):
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{title}}}}} \\")
        for model in MODEL_NAMES:
            row = summary.loc[summary.cenario.eq(scenario) & summary.modelo.eq(model)].iloc[0]
            lines.append(
                f"{MODEL_NAMES[model]} & {pct(row.acuracia)} & "
                f"{pct(row.acuracia_balanceada)} & {pct(row.recall_macro)} & "
                f"{pct(row.f1_macro)} " + r"\\"
            )
        if scenario == "mq":
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{0.1cm}",
        r"\parbox{\linewidth}{\footnotesize Em classificação multiclasse, o recall macro é numericamente igual à acurácia balanceada. O solo binário compõe o alvo de quatro classes e também integra a segunda configuração de entradas.}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def per_class_table(by_class: pd.DataFrame, scenario: str) -> str:
    title = ("apenas cinco sensores MQ" if scenario == "mq" else
             "cinco sensores MQ, solo binário, temperatura e pressão")
    label = ("tab:loso_por_classe_mq" if scenario == "mq" else
             "tab:loso_por_classe_mq_ambiente")
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        rf"\caption{{Precisão, recall e F1 por classe para os classificadores com {title}, na validação LOSO por vaso. As métricas são calculadas por leitura.}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Modelo & Classe & Leituras & Precisão (\%) & Recall (\%) & F1 (\%) \\",
        r"\midrule",
    ]
    for index, model in enumerate(MODEL_NAMES):
        if index:
            lines.append(r"\midrule")
        block = by_class.loc[by_class.cenario.eq(scenario) & by_class.modelo.eq(model)]
        assert len(block) == 4
        for _, row in block.sort_values("classe_4").iterrows():
            class_id = int(row.classe_4)
            name = MODEL_NAMES[model] if class_id == 0 else ""
            lines.append(
                f"{name} & {class_id} ({CLASS_NAMES[class_id]}) & "
                f"{integer(int(row.leituras))} & {pct(row.precisao)} & "
                f"{pct(row.recall)} & {pct(row.f1)} " + r"\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    summary = pd.read_csv(RESULTS / "tabela_modelos_quatro_classes.csv")
    by_class = pd.read_csv(RESULTS / "metricas_por_classe_todos_modelos.csv")
    assert len(summary) == 12 and len(by_class) == 48

    preface = r"""\subsection{Análises exploratórias: quatro classes, sensores MQ, variáveis ambientais e classificadores}
\label{subsec:res_mq_quatro_classes}

As 52.486 leituras foram reorganizadas em quatro categorias: saudável seco (classe 0), saudável molhado (classe 1), infectado seco (classe 2) e infectado molhado (classe 3). Os termos ``saudável'' e ``infectado'' designam os grupos experimentais controle e inoculado, sem confirmação nematológica individual. A condição binária do solo preservou a codificação anterior (1 = seco; 0 = molhado). A validação LOSO manteve um vaso fora do treinamento em cada uma das dez rodadas. As métricas por leitura dos seis classificadores são apresentadas na Tabela~\ref{tab:loso_modelos_4classes}; as métricas por classe estão nas Tabelas~\ref{tab:loso_por_classe_mq} e~\ref{tab:loso_por_classe_mq_ambiente}.

Com apenas os cinco sensores MQ, o \textit{Extra Trees} (ET) classificou corretamente 47.989 das 52.486 leituras (91,43\%). Com MQ, condição do solo, temperatura e pressão, acertou 50.641 leituras (96,48\%), diferença descritiva de 5,05 pontos percentuais. Com apenas condição do solo, temperatura e pressão, sem MQ, o ET acertou 46.021 leituras (87,68\%). Essas comparações são exploratórias porque as entradas e as coletas analisadas foram escolhidas com base nos mesmos dez vasos.

A inclusão da condição do solo, da temperatura e da pressão elevou a acurácia dos seis classificadores nesta tarefa de quatro classes. Na configuração com todas as entradas, o ET apresentou a maior acurácia (96,48\%), seguido pela MLP (94,10\%), pelo ensemble (92,87\%), pelo k-NN (92,81\%), pelo \textit{Random Forest} (90,96\%) e pela TCN (90,14\%). O ensemble reuniu ET, \textit{Random Forest}, TCN, MLP e k-NN pela média não ponderada das quatro probabilidades de classe; sua composição foi definida após a inspeção de desempenhos anteriores e é exploratória.

O recall da classe 3 (infectado molhado) foi de 88,36\% para o ET com todas as entradas, inferior ao da classe 2 (infectado seco; 99,99\%). A condição do solo integra a definição do alvo e também a segunda configuração de entradas. Assim, o acerto das quatro classes inclui a identificação da condição seca ou molhada e não deve ser interpretado isoladamente como detecção de inoculação. As diferenças entre modelos são descritivas, sem teste pareado de superioridade.
"""
    section = "\n\n".join([
        preface.strip(), global_table(summary),
        per_class_table(by_class, "mq"),
        per_class_table(by_class, "mq_ambiente"),
    ]) + "\n"
    path = OUT / "secao_resultados_quatro_classes.tex"
    path.write_text(section, encoding="utf-8")
    markdown = []
    for scenario, title in (
        ("mq", "Cinco sensores MQ"),
        ("mq_ambiente", "Cinco sensores MQ + solo, temperatura e pressão"),
    ):
        markdown.extend([f"## {title}", "", "| Modelo | Classe | Leituras | Precisão | Recall | F1 |",
                         "|---|---:|---:|---:|---:|---:|"])
        for model in MODEL_NAMES:
            block = by_class.loc[by_class.cenario.eq(scenario) & by_class.modelo.eq(model)]
            for _, row in block.sort_values("classe_4").iterrows():
                markdown.append(
                    f"| {MODEL_NAMES[model]} | {int(row.classe_4)} | {integer(int(row.leituras))} | "
                    f"{pct(row.precisao)}% | {pct(row.recall)}% | {pct(row.f1)}% |"
                )
        markdown.append("")
    (OUT / "metricas_por_classe_todos_modelos.md").write_text(
        "\n".join(markdown), encoding="utf-8"
    )
    print(path)
    print("Linhas:", len(section.splitlines()))


if __name__ == "__main__":
    main()
