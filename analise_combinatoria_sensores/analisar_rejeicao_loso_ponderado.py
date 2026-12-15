"""Aplica uma regra ilustrativa de rejeicao as previsoes LOSO ja salvas.

Uso: .venv/Scripts/python.exe analise_combinatoria_sensores/analisar_rejeicao_loso_ponderado.py
Nao reajusta modelos nem calibra probabilidades.
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent / "loso_55946_ponderado_solo_binario"
OUT = BASE / "rejeicao_limiar_070"
THRESHOLD = 0.70
SCENARIOS = ("mq", "mq_ambiente")
MODELS = ("et", "rf", "tcn", "mlp", "knn", "ensemble")


def apply_rule(pred: pd.DataFrame) -> pd.DataFrame:
    assert len(pred) == 55_946
    assert pred.linha_filtrada.is_unique
    assert pred.linha_filtrada.to_numpy().tolist() == list(range(len(pred)))
    assert set(pred.Classe) == {0, 1}
    assert pred.Vaso_id.nunique() == 10
    assert pred.groupby("Vaso_id").fold.nunique().eq(1).all()
    p1 = pred.probabilidade_classe_1.to_numpy(dtype=float)
    assert np.isfinite(p1).all() and ((0 <= p1) & (p1 <= 1)).all()
    p0 = 1 - p1
    decision = np.full(len(pred), "indeterminada", dtype=object)
    decision[p0 >= THRESHOLD] = "0"
    decision[p1 >= THRESHOLD] = "1"
    assert not np.any((p0 >= THRESHOLD) & (p1 >= THRESHOLD))

    result = pred[["linha_filtrada", "Coleta", "Vaso_id", "Classe", "Tempo", "fold"]].copy()
    result["probabilidade_classe_0"] = p0
    result["probabilidade_classe_1"] = p1
    result["confianca_maxima"] = np.maximum(p0, p1)
    result["decisao"] = decision
    result["aceita"] = decision != "indeterminada"
    result["acerto_se_aceita"] = result.aceita & (decision == result.Classe.astype(str).to_numpy())
    return result


def summarize(result: pd.DataFrame, scenario: str, model: str) -> dict:
    accepted = int(result.aceita.sum())
    rejected = len(result) - accepted
    correct = int(result.acerto_se_aceita.sum())
    original_errors = int((result.Classe != (result.probabilidade_classe_1 >= 0.5).astype(int)).sum())
    return {
        "cenario": scenario,
        "modelo": model,
        "limiar": THRESHOLD,
        "leituras": len(result),
        "decisoes": accepted,
        "preditas_classe_0_inoculado": int(result.decisao.eq("0").sum()),
        "preditas_classe_1_controle": int(result.decisao.eq("1").sum()),
        "indeterminadas": rejected,
        "cobertura": accepted / len(result),
        "acertos_nas_decisoes": correct,
        "erros_nas_decisoes": accepted - correct,
        "acuracia_entre_decisoes": correct / accepted if accepted else float("nan"),
        "rejeicoes_classe_0": int(((result.Classe == 0) & ~result.aceita).sum()),
        "rejeicoes_classe_1": int(((result.Classe == 1) & ~result.aceita).sum()),
        "erros_sem_rejeicao": original_errors,
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    summary = []
    for scenario in SCENARIOS:
        for model in MODELS:
            pred = pd.read_csv(BASE / f"predicoes_{scenario}_{model}.csv")
            result = apply_rule(pred)
            summary.append(summarize(result, scenario, model))
            if scenario == "mq_ambiente" and model == "et":
                result.to_csv(OUT / "decisoes_et_mq_ambiente.csv", index=False)
                by_pot = (result.groupby(["Vaso_id", "Classe"], as_index=False)
                          .agg(leituras=("aceita", "size"),
                               decisoes=("aceita", "sum"),
                               acertos_nas_decisoes=("acerto_se_aceita", "sum")))
                by_pot["indeterminadas"] = by_pot.leituras - by_pot.decisoes
                by_pot["cobertura"] = by_pot.decisoes / by_pot.leituras
                by_pot["acuracia_entre_decisoes"] = (
                    by_pot.acertos_nas_decisoes / by_pot.decisoes.replace(0, np.nan)
                )
                by_pot.to_csv(OUT / "et_mq_ambiente_por_vaso.csv", index=False)

    table = pd.DataFrame(summary)
    assert len(table) == 12
    assert (table.preditas_classe_0_inoculado + table.preditas_classe_1_controle
            == table.decisoes).all()
    assert (table.decisoes + table.indeterminadas == table.leituras).all()
    table.to_csv(OUT / "resumo_classificadores.csv", index=False)
    (OUT / "LEIA-ME.txt").write_text(
        """REJEICAO ILUSTRATIVA NAS PREVISOES LOSO COM PESOS DE CLASSE

Base: 55.946 leituras, 31 coletas, 10 vasos. Classe 0 = inoculado;
classe 1 = controle. Os pesos de classe dos classificadores foram
calculados apenas nos nove vasos de treino de cada rodada LOSO.

Regra aplicada a cada leitura: se P(0) >= 0,70, decidir classe 0;
se P(1) >= 0,70, decidir classe 1; caso contrario, 'indeterminada'.
Como P(0) + P(1) = 1, a regiao indeterminada equivale a 0,30 < P(1) < 0,70.
Este limiar de 0,70 veio como EXEMPLO, nao foi escolhido em validacao interna.
As probabilidades dos modelos nao foram calibradas. 'Indeterminada' significa
baixa confianca relativa entre as duas classes, NAO uma terceira classe
biologica nem prova de que a leitura esta fora das duas distribuicoes.

resumo_classificadores.csv: cobertura, contagens previstas nas classes 0 e 1,
e acuracia entre as decisoes para os seis classificadores, so MQ e MQ +
ambiente. As contagens por classe sao PREDICOES, nao diagnosticos confirmados.
Compare sempre cobertura e acuracia entre as decisoes;
acuracia entre decisoes usa apenas as leituras que nao foram rejeitadas.
decisoes_et_mq_ambiente.csv: probabilidades e decisao por leitura do ET.
et_mq_ambiente_por_vaso.csv: cobertura e acertos do ET por vaso de teste.

Leituras de um mesmo vaso sao correlacionadas. Para avaliar uma regra
operacional, calibrar probabilidades e selecionar limiar dentro dos vasos
de treino de cada fold externo, mantendo o vaso de teste intocado.
""",
        encoding="utf-8",
    )
    print(table.to_string(index=False))
    print("Saida:", OUT)


if __name__ == "__main__":
    main()
