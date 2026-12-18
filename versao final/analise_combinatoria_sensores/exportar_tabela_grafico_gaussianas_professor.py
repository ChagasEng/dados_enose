"""Exporta para o professor os números do gráfico gaussiano antigo (dois painéis).

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/exportar_tabela_grafico_gaussianas_professor.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ajustar_gaussianas_confianca_loso import (
    N, OUT, SOURCE, fitted_components, first_crossing,
)


def main() -> None:
    pred = pd.read_csv(SOURCE / "predicoes_mq_ambiente_et.csv")
    assert len(pred) == N
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    confidence = np.maximum(p1, 1 - p1)
    correct = pred.predicao.to_numpy() == pred.Classe.to_numpy()
    fit = fitted_components(confidence, correct)
    assert fit["n_right"] == 53_938 and fit["n_wrong"] == 2_008

    edges = np.linspace(0.5, 1.0, 26)
    width = edges[1] - edges[0]
    center = (edges[:-1] + edges[1:]) / 2
    counts_right, _ = np.histogram(confidence[correct], bins=edges)
    counts_wrong, _ = np.histogram(confidence[~correct], bins=edges)
    bins = pd.DataFrame({
        "faixa_inicio": edges[:-1],
        "faixa_fim": edges[1:],
        "centro": center,
        "leituras_na_faixa": counts_right + counts_wrong,
        "acertos_na_faixa": counts_right,
        "erros_na_faixa": counts_wrong,
        "densidade_observada_acertos": counts_right / (fit["n_right"] * width),
        "densidade_gaussiana_acertos": fit["pdf_right"](center),
        "densidade_observada_erros": counts_wrong / (fit["n_wrong"] * width),
        "densidade_gaussiana_erros": fit["pdf_wrong"](center),
        "percentual_acertos_na_faixa": 100 * counts_right / fit["n_right"],
        "percentual_erros_na_faixa": 100 * counts_wrong / fit["n_wrong"],
    })
    assert int(bins.leituras_na_faixa.sum()) == N

    grid = np.round(np.arange(0.5, 0.851, 0.01), 2)
    accepted = confidence[None, :] >= grid[:, None]
    n_accepted = accepted.sum(axis=1)
    n_errors = (accepted & ~correct[None, :]).sum(axis=1)
    risks = pd.DataFrame({
        "limiar": grid,
        "leituras_classificadas": n_accepted,
        "acertos_classificados": n_accepted - n_errors,
        "erros_classificados": n_errors,
        "leituras_indeterminadas": N - n_accepted,
        "cobertura_percentual": 100 * n_accepted / N,
        "erro_observado_percentual": 100 * n_errors / n_accepted,
        "erro_gaussiano_ponderado_percentual": 100 * fit["gaussian_risk"](grid),
    })
    dense_left = np.linspace(0.5, 1.0, 501)
    left_curve = pd.DataFrame({
        "confianca": dense_left,
        "densidade_gaussiana_acertos": fit["pdf_right"](dense_left),
        "densidade_gaussiana_erros": fit["pdf_wrong"](dense_left),
    })
    dense_right = np.linspace(0.5, 0.85, 351)
    dense_accepted = confidence[None, :] >= dense_right[:, None]
    dense_n = dense_accepted.sum(axis=1)
    dense_e = (dense_accepted & ~correct[None, :]).sum(axis=1)
    right_curve = pd.DataFrame({
        "limiar": dense_right,
        "erro_observado_percentual": 100 * dense_e / dense_n,
        "erro_gaussiano_ponderado_percentual": 100 * fit["gaussian_risk"](dense_right),
    })

    equal_cross = first_crossing(lambda x: fit["pdf_right"](x) - fit["pdf_wrong"](x))
    weighted_cross = first_crossing(lambda x: fit["prior_right"] * fit["pdf_right"](x)
                                    - fit["prior_wrong"] * fit["pdf_wrong"](x))
    risk_grid = np.linspace(0.5, 0.99, 4901)
    gauss_threshold = risk_grid[np.flatnonzero(fit["gaussian_risk"](risk_grid) <= 0.01)[0]]
    observed_threshold = float(risks.loc[risks.erro_observado_percentual <= 1, "limiar"].iloc[0])
    points = pd.DataFrame([
        ("Leituras LOSO", N, "Total avaliado"),
        ("Acertos", fit["n_right"], "Previsões corretas"),
        ("Erros", fit["n_wrong"], "Previsões incorretas"),
        ("Média da confiança: acertos", fit["mu_right"], "Normal ajustada aos acertos"),
        ("Desvio da confiança: acertos", fit["sd_right"], "Normal ajustada aos acertos"),
        ("Média da confiança: erros", fit["mu_wrong"], "Normal ajustada aos erros"),
        ("Desvio da confiança: erros", fit["sd_wrong"], "Normal ajustada aos erros"),
        ("Cruzamento normalizado do painel esquerdo", equal_cross,
         "Não considera incidência: perto de 69,7% no gráfico antigo"),
        ("Cruzamento ponderado pela incidência", weighted_cross,
         "Considera 53.938 acertos e 2.008 erros; não define limiar operacional"),
        ("Limiar gaussiano para até 1% de erro", gauss_threshold,
         "Modelo ajustado; marcado perto de 63,5% no painel direito"),
        ("Limiar observado para até 1% de erro", observed_threshold,
         "Primeiro valor na grade de 1 ponto percentual"),
        ("Limiar anterior", 0.70, "70% usado no estudo exploratório"),
    ], columns=["medida", "valor", "interpretacao"])
    summary_for_professor = pd.DataFrame([
        ("Base", "Extra Trees, MQ + ambiente; LOSO por vaso; 55.946 leituras."),
        ("Painel esquerdo", "Frequências observadas por faixas de 2 pontos percentuais e gaussianas comuns ajustadas e condicionadas à confiança entre 50% e 100%."),
        ("Cruzamento 69,7%", "Densidades normalizadas separadamente dentro de acertos e erros. Não considera que os grupos têm tamanhos diferentes."),
        ("Cruzamento com incidência", "Ao ponderar 53.938 acertos e 2.008 erros, o cruzamento das densidades ocorre em 55,6%."),
        ("Painel direito", "Erro entre as leituras classificadas conforme o limiar: curva azul prevista pelas gaussianas ponderadas; curva preta calculada diretamente das leituras."),
        ("Limiar previsto para 1%", f"{gauss_threshold:.1%} pela aproximação gaussiana."),
        ("Limiar observado para 1%", f"{observed_threshold:.0%} na grade de 1 ponto percentual: 492 erros em 50.369 leituras classificadas (0,98%)."),
        ("Limiar de 70%", "45.715 leituras classificadas, 125 erros (0,27%) e 10.231 indeterminadas."),
        ("Interpretação", "O cruzamento de 69,7% não justifica o limiar de 70%. As gaussianas são aproximações descritivas; os dados têm picos nas bordas."),
        ("Abas de dados", "Esquerda_faixas_2pp e Direita_limiares_1pp são as tabelas resumidas. As abas *_curva_0_1pp contêm os pontos finos das linhas. Todos_classificadores traz os seis modelos nos dois cenários."),
    ], columns=["item", "explicacao"])

    all_models = pd.read_csv(OUT / "resumo_gaussianas_todos_modelos.csv")
    all_models = all_models[[
        "cenario", "modelo", "leituras", "acertos", "erros",
        "cruzamento_gaussianas_pesos_iguais",
        "cruzamento_gaussianas_ponderado_incidencia",
        "limiar_gaussiano_erro_cumulativo_ate_1pct",
        "limiar_empirico_erro_cumulativo_ate_1pct",
    ]]

    base = OUT / "tabela_para_professor_grafico_gaussianas_et"
    bins.to_csv(base.with_name(base.name + "_faixas_2pp.csv"), index=False,
                sep=";", decimal=",", encoding="utf-8-sig")
    risks.to_csv(base.with_name(base.name + "_limiares_1pp.csv"), index=False,
                 sep=";", decimal=",", encoding="utf-8-sig")
    with pd.ExcelWriter(base.with_suffix(".xlsx"), engine="openpyxl") as writer:
        for sheet, data in (
            ("Resumo_para_professor", summary_for_professor),
            ("Pontos_do_grafico", points),
            ("Esquerda_faixas_2pp", bins),
            ("Direita_limiares_1pp", risks),
            ("Esquerda_curva_0_1pp", left_curve),
            ("Direita_curva_0_1pp", right_curve),
            ("Todos_classificadores", all_models),
        ):
            data.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cells in ws.columns:
                letter = cells[0].column_letter
                maximum = max(len(str(c.value)) if c.value is not None else 0 for c in cells[:100])
                ws.column_dimensions[letter].width = min(maximum + 3, 62)
    print(base.with_suffix(".xlsx"))
    print(points.to_string(index=False))


if __name__ == "__main__":
    main()
