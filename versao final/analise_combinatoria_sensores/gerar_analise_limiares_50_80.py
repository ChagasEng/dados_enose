"""Tabela e grafico empiricos dos cortes 50%-80% para ET MQ + ambiente.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/gerar_analise_limiares_50_80.py
As previsoes LOSO ja salvas sao apenas analisadas; nenhum modelo e treinado.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "loso_55946_ponderado_solo_binario"
OUT = BASE / "analise_limiares_probabilidade" / "limiares_50_80"
SOURCE = BASE / "predicoes_mq_ambiente_et.csv"
PREVIOUS = BASE / "analise_limiares_probabilidade" / "curva_limiares_todos_modelos.csv"


def br(value: float, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(SOURCE)
    assert len(pred) == 55_946 and pred.Vaso_id.nunique() == 10
    assert pred.Coleta.nunique() == 31
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    y = pred.Classe.to_numpy(dtype=int)
    predicted = pred.predicao.to_numpy(dtype=int)
    assert np.isfinite(p1).all() and np.all((p1 >= 0) & (p1 <= 1))
    assert np.array_equal(predicted, (p1 >= 0.5).astype(int))
    score = np.maximum(p1, 1 - p1)
    correct = predicted == y
    n_correct, n_error = int(correct.sum()), int((~correct).sum())
    assert (n_correct, n_error) == (53_938, 2_008)

    rows = []
    for pct in range(50, 81):
        accepted = score >= pct / 100
        n_accepted = int(accepted.sum())
        hits = int((accepted & correct).sum())
        errors = n_accepted - hits
        rows.append({
            "limiar_pct": pct,
            "aceitas": n_accepted,
            "indeterminadas": len(pred) - n_accepted,
            "cobertura_pct": 100 * n_accepted / len(pred),
            "acertos_aceitos": hits,
            "erros_aceitos": errors,
            "erro_entre_aceitas_pct": 100 * errors / n_accepted,
            "acuracia_entre_aceitas_pct": 100 * hits / n_accepted,
            "erros_rejeitados": n_error - errors,
            "acertos_rejeitados": n_correct - hits,
            "fracao_erros_rejeitados_pct": 100 * (n_error - errors) / n_error,
            "fracao_acertos_rejeitados_pct": 100 * (n_correct - hits) / n_correct,
        })
    table = pd.DataFrame(rows)
    table["j_rejeicao"] = (table.fracao_erros_rejeitados_pct
                           - table.fracao_acertos_rejeitados_pct) / 100
    assert (table.aceitas + table.indeterminadas == len(pred)).all()
    assert (table.acertos_aceitos + table.erros_aceitos == table.aceitas).all()
    assert (table.acertos_rejeitados + table.erros_rejeitados == table.indeterminadas).all()

    accepted_681 = score >= .681
    accepted_681_n = int(accepted_681.sum())
    errors_681 = int((accepted_681 & ~correct).sum())
    coverage_681 = 100 * accepted_681_n / len(pred)
    error_681 = 100 * errors_681 / accepted_681_n
    assert error_681 < .5

    old = pd.read_csv(PREVIOUS)
    old = old[(old.cenario == "mq_ambiente") & (old.modelo == "et")].copy()
    old["limiar_pct"] = (old.limiar * 100).round().astype(int)
    merged = table.merge(old, on="limiar_pct", validate="one_to_one")
    assert len(merged) == 31
    for new, prior in (("aceitas", "classificadas"), ("erros_aceitos", "erros"),
                       ("erros_rejeitados", "erros_rejeitados"),
                       ("acertos_rejeitados", "acertos_rejeitados")):
        assert np.array_equal(merged[new if new not in ("erros_rejeitados", "acertos_rejeitados")
                                     else new + "_x"].to_numpy(),
                              merged[prior if prior not in ("erros_rejeitados", "acertos_rejeitados")
                                     else prior + "_y"].to_numpy())

    # Reamostragem descritiva da unidade vaso, sem reestimar o modelo ou o corte.
    rng = np.random.default_rng(20261210)
    draws = rng.integers(0, 10, size=(20_000, 10))
    pot_ids = sorted(pred.Vaso_id.unique())
    pot = pred.Vaso_id.to_numpy()
    bootstrap_rows = []
    for pct in (65, 68, 69, 70, 72):
        accepted = score >= pct / 100
        counts = np.array([[(accepted & (pot == pid)).sum(),
                            (accepted & ~correct & (pot == pid)).sum()]
                           for pid in pot_ids], dtype=int)
        sampled = counts[draws].sum(axis=1)
        error_rates = 100 * sampled[:, 1] / sampled[:, 0]
        lo, hi = np.quantile(error_rates, [.025, .975])
        bootstrap_rows.append({"limiar_pct": pct,
                               "erro_p2_5_pct": lo,
                               "erro_p97_5_pct": hi,
                               "vasos_com_erro_aceito": int((counts[:, 1] > 0).sum())})
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(OUT / "reamostragem_descritiva_por_vaso.csv", index=False,
                     sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")

    table.to_csv(OUT / "tabela_limiares_50_80.csv", index=False, sep=";",
                 decimal=",", encoding="utf-8-sig", float_format="%.6f")
    with pd.ExcelWriter(OUT / "tabela_limiares_50_80.xlsx", engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Limiares_50_80", index=False)
        sheet = writer.sheets["Limiares_50_80"]
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width = min(
                42, max(15, max(len(str(c.value)) for c in col if c.value is not None) + 2)
            )

    fig, axes = plt.subplots(3, 1, figsize=(11, 11), sharex=True, layout="constrained")
    x = table.limiar_pct
    axes[0].plot(x, table.erro_entre_aceitas_pct, "o-", color="#b43b3b", ms=3)
    axes[0].axhline(1, color="#ad6c12", ls="--", lw=1.2, label="Meta de erro: 1%")
    axes[0].axhline(.5, color="#67499a", ls="--", lw=1.2, label="Meta de erro: 0,5%")
    axes[0].set_ylabel("Erro entre aceitas (%)")
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].plot(x, table.cobertura_pct, "o-", color="#246c9b", ms=3)
    axes[1].set_ylabel("Cobertura (%)")
    axes[2].plot(x, table.fracao_erros_rejeitados_pct, "o-", color="#b43b3b",
                 ms=3, label="Erros rejeitados / erros totais")
    axes[2].plot(x, table.fracao_acertos_rejeitados_pct, "o-", color="#246c9b",
                 ms=3, label="Acertos rejeitados / acertos totais")
    axes[2].set_ylabel("Fração rejeitada (%)")
    axes[2].set_xlabel("Limiar do escore máximo (%)")
    axes[2].legend(loc="center right", frameon=False)
    for ax in axes:
        for threshold, color in ((65, "#ad6c12"), (68, "#247a52"), (71, "#67499a")):
            ax.axvline(threshold, color=color, lw=1, ls=":")
        ax.grid(alpha=.2)
        ax.set_xlim(50, 80)
        ax.set_xticks(range(50, 81, 2))
    fig.suptitle("Extra Trees MQ + ambiente | LOSO por vaso | 55.946 leituras")
    fig.savefig(OUT / "grafico_limiares_50_80.png", dpi=180)
    fig.savefig(OUT / "grafico_limiares_50_80.pdf")
    plt.close(fig)

    def value(pct: int, column: str):
        return table.loc[table.limiar_pct == pct, column].iloc[0]

    md = [
        "# Cortes de 50% a 80% — Extra Trees com MQ + ambiente",
        "",
        "**Fonte:** 55.946 previsões individuais de validação LOSO por vaso "
        "(10 vasos, 31 coletas). O modelo acertou 53.938 e errou 2.008 "
        "sem rejeição. Classes: 0 = inoculado; 1 = controle.",
        "",
        "Para cada leitura, `S = max[P(0), P(1)]`. A classificação é aceita "
        "quando `S >= limiar`; caso contrário, fica indeterminada. "
        "O percentual da tabela é erro entre as leituras **aceitas**, "
        "não o percentual de erros rejeitados.",
        "",
        "| Corte | Aceitas | Cobertura | Erros aceitos | Erro entre aceitas | Erros rejeitados | Acertos rejeitados |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        md.append(f"| {row.limiar_pct}% | {br(row.aceitas, 0)} | "
                  f"{br(row.cobertura_pct)}% | {br(row.erros_aceitos, 0)} | "
                  f"{br(row.erro_entre_aceitas_pct, 3)}% | "
                  f"{br(row.erros_rejeitados, 0)} | {br(row.acertos_rejeitados, 0)} |")
    md += [
        "",
        "![Efeito do limiar de 50% a 80%](grafico_limiares_50_80.png)",
        "",
        "## Critério para escolher o corte",
        "",
        "Se a regra for **maximizar a cobertura sujeito a um teto de erro observado "
        "entre as aceitas**, o menor corte da grade de 1 ponto percentual que "
        f"atinge até 1% é **65%**: erro {br(value(65, 'erro_entre_aceitas_pct'), 3)}%, "
        f"cobertura {br(value(65, 'cobertura_pct'))}%. Para o teto de 0,5%, "
        f"o corte é **69%**: erro {br(value(69, 'erro_entre_aceitas_pct'), 3)}%, "
        f"cobertura {br(value(69, 'cobertura_pct'))}%. "
        f"Em 68%, o erro é {br(value(68, 'erro_entre_aceitas_pct'), 4)}%, "
        "portanto supera 0,5% por pequena margem; arredondá-lo a duas "
        "casas esconde esse fato.",
        "",
        "A escolha do teto de 1% ou 0,5% é uma **exigência operacional** "
        "a definir antes de usar o sistema. Os dados medem as consequências "
        "de cada escolha, mas não fixam sozinhos qual erro é aceitável.",
        "",
        "## Proposta de 68% como compromisso exploratório",
        "",
        "| Meta aproximada de erro | Corte em passos de 1 pp | Erro observado | Cobertura | Erros ainda aceitos | Acertos rejeitados |",
        "|---:|---:|---:|---:|---:|---:|",
        "| 1% | 65% | 0,977% | 90,03% | 492 | 4.061 |",
        "| 0,5% | 68% | 0,5017% | 83,72% | 235 | 7.335 |",
        "| 0,25% | 71% | 0,160% | 80,30% | 72 | 9.085 |",
        "",
        "Adotar **68%** expressa uma meta **aproximada** de 0,5% de erro "
        "observado, mantendo 83,72% das leituras classificadas. Em relação "
        "ao corte de 65%, elimina 257 erros adicionais, com 3.274 acertos "
        "adicionais rejeitados e perda de 6,31 pontos percentuais de "
        "cobertura. Em relação a 71%, preserva 1.750 acertos e 3,42 pontos "
        "percentuais de cobertura, mas aceita 163 erros adicionais. "
        "Esses números expõem o preço de escolher 1%, 0,5% ou 0,25%; "
        "não demonstram que o valor intermediário seja universalmente ótimo.",
        "",
        "A média aritmética entre 0,25% e 1% é 0,625%; 0,5% é a média "
        "geométrica. Ser intermediário, por si, não justifica a meta. "
        "A justificativa precisa vir de uma exigência anterior à análise: "
        "risco máximo tolerado, capacidade de repetir leituras "
        "indeterminadas ou custo relativo de erro e abstenção. "
        "Se a exigência for **no máximo 0,5%** nesta amostra, 68,0% "
        f"não cumpre; **68,1%** cumpre, com erro {br(error_681, 4)}% "
        f"e cobertura {br(coverage_681)}%. O corte de 68,1% também foi "
        "identificado nestas mesmas previsões, de modo que essa precisão "
        "não substitui validação em vasos novos.",
        "",
        "## Troca entre erros e acertos rejeitados",
        "",
    ]
    for lo, hi in ((65, 68), (68, 69), (69, 70), (70, 72)):
        de = int(value(hi, "erros_rejeitados") - value(lo, "erros_rejeitados"))
        da = int(value(hi, "acertos_rejeitados") - value(lo, "acertos_rejeitados"))
        md.append(f"- De **{lo}% para {hi}%**: rejeitam-se mais **{br(de, 0)} erros** "
                  f"e **{br(da, 0)} acertos** ({br(da / de, 1)} acertos por erro adicional removido).")
    best_j = table.loc[table.j_rejeicao.idxmax()]
    md += [
        "",
        "Os cortes acima formam uma troca: elevar o limiar reduz os erros "
        "aceitos e a cobertura ao mesmo tempo. Se a tarefa específica fosse "
        "**identificar erros do classificador com peso igual para a taxa de "
        "erros capturados e a taxa de acertos preservados**, o índice "
        "`J = erros_rejeitados/2.008 - acertos_rejeitados/53.938` "
        f"atingiria seu máximo nesta grade em **{int(best_j.limiar_pct)}%** "
        f"(`J = {br(best_j.j_rejeicao, 3)}`). Isso é outro objetivo, com "
        "pesos próprios; não define o melhor corte para a aplicação.",
        "",
        "**70%** mantém erro observado de "
        f"{br(value(70, 'erro_entre_aceitas_pct'), 3)}% com cobertura de "
        f"{br(value(70, 'cobertura_pct'))}%. Em relação a 69%, elimina "
        "56 erros adicionais e deixa 469 acertos adicionais indeterminados. "
        "Logo, não há fundamento empírico para chamar 70% de ótimo sem "
        "explicitar o valor dessa troca. O corte de 65% é justificável se "
        "1% for o teto; 69% se o teto for 0,5%. O corte de 68% fica "
        "próximo da segunda meta, mas não a satisfaz exatamente.",
        "",
        "## Limite da inferência",
        "",
        "Os cortes foram comparados nas mesmas previsões LOSO usadas para "
        "selecioná-los. As leituras de um vaso são correlacionadas; portanto, "
        "55.946 leituras não equivalem a 55.946 unidades independentes. "
        "Uma reamostragem descritiva de 20.000 conjuntos de dez vasos "
        "(com reposição) deu intervalo percentil de 2,5% a 97,5% para "
        f"o erro de **0 a {br(bootstrap.loc[bootstrap.limiar_pct == 65, 'erro_p97_5_pct'].iloc[0], 3)}%** "
        "no corte 65% e de "
        f"**0 a {br(bootstrap.loc[bootstrap.limiar_pct == 69, 'erro_p97_5_pct'].iloc[0], 3)}%** "
        "no corte 69%. Esses intervalos descrevem a instabilidade entre "
        "os dez vasos observados; não são validação externa nem "
        "intervalos de garantia para vasos futuros. "
        "Estes são resultados descritivos, sem garantia da mesma taxa de "
        "erro em vasos novos. O escore do Extra Trees não está calibrado "
        "como probabilidade individual de acerto. Para afirmar um corte "
        "operacional, a meta deve ser pré-especificada e o corte escolhido "
        "somente com vasos de treino em validação aninhada, seguido de "
        "avaliação em vasos externos ou novos.",
        "",
        "**Reprodução:** `gerar_analise_limiares_50_80.py` lê "
        "`predicoes_mq_ambiente_et.csv` e verifica cada contagem contra "
        "`curva_limiares_todos_modelos.csv`. A tabela completa também está "
        "em CSV e XLSX nesta pasta; o gráfico está em PNG e PDF. A "
        "reamostragem descritiva por vaso está em CSV.",
        "",
    ]
    (OUT / "analise_limiares_50_80.md").write_text("\n".join(md), encoding="utf-8")
    print(OUT)
    print(table.loc[table.limiar_pct.isin([65, 68, 69, 70, 72]),
                    ["limiar_pct", "cobertura_pct", "erro_entre_aceitas_pct",
                     "erros_rejeitados", "acertos_rejeitados"]].to_string(index=False))
    print("J maximo:", int(best_j.limiar_pct), best_j.j_rejeicao)


if __name__ == "__main__":
    main()
