"""Recalcula a classificação seletiva a partir das previsões externas salvas."""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
FONTES = {
    "completa": ("baselines_fixos_base_completa", 63492,
                 ["nove_entradas", "somente_mq", "somente_ambientais", "logistica_nove_entradas"]),
    "ponderada": ("loso_55946_ponderado_solo_binario", 55946, ["mq_ambiente_et"]),
    "balanceada": ("loso_balanceado_52486_solo_binario", 52486, ["mq_ambiente_et"]),
}


def resumir(df, corte):
    # Comparações diretas evitam arredondar 1 - 0.68 para baixo na fronteira.
    p = df.probabilidade_classe_1
    aceita = (p <= (100 - corte) / 100) | (p >= corte / 100)
    erro = df.predicao != df.Classe
    n = int(aceita.sum())
    e = int((erro & aceita).sum())
    return dict(total=len(df), decisoes=n, indeterminadas=len(df)-n,
                cobertura=n/len(df), acertos=n-e, erros=e,
                risco=e/n if n else None, acuracia_condicional=(n-e)/n if n else None,
                erros_retidos=int((erro & ~aceita).sum()),
                acertos_retidos=int((~erro & ~aceita).sum()))


def main():
    totais, grupos = [], []
    for base, (pasta, tamanho, modelos) in FONTES.items():
        referencia = None
        for modelo in modelos:
            df = pd.read_csv(OUT.parent / pasta / f"predicoes_{modelo}.csv",
                             float_precision="round_trip")
            p = df.probabilidade_classe_1
            assert len(df) == tamanho and p.between(0, 1).all()
            assert df.Classe.isin([0, 1]).all() and (df.predicao == (p >= .5)).all()
            assert len(df[["Vaso_id", "Classe", "fold"]].drop_duplicates()) == 10
            assert df.Vaso_id.nunique() == df.fold.nunique() == 10
            chaves = df[["Vaso_id", "Classe", "fold", "Coleta", "Tempo"]]
            if referencia is not None:
                pd.testing.assert_frame_equal(chaves, referencia)
            referencia = chaves
            for corte in [50, 60, 68, 70, 80, 90]:
                info = dict(base=base, modelo=modelo, limiar_pct=corte)
                totais.append(dict(**info, **resumir(df, corte)))
                for (classe, vaso), parte in df.groupby(["Classe", "Vaso_id"]):
                    grupos.append(dict(**info, classe=classe, vaso=vaso, **resumir(parte, corte)))
    pd.DataFrame(totais).to_csv(OUT / "resultados.csv", index=False)
    pd.DataFrame(grupos).to_csv(OUT / "por_vaso.csv", index=False)


if __name__ == "__main__":
    main()
