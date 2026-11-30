"""Audita grupos, condicao do solo e rejeicao na base da tabela de 52.486."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "loso_balanceado_52486_solo_binario"
OUT = ROOT / "auditoria_condicoes_52486"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(BASE / "base_balanceada.csv")
    pred = pd.read_csv(BASE / "predicoes_mq_ambiente_et.csv")
    assert len(data) == len(pred) == 52_486
    assert data.linha_balanceada.equals(pred.linha_balanceada)
    assert data.Classe.equals(pred.Classe)
    data["erro_et"] = data.Classe.ne(pred.predicao)
    data["probabilidade_classe_1_et"] = pred.probabilidade_classe_1
    data["confianca_et"] = np.maximum(
        data.probabilidade_classe_1_et, 1 - data.probabilidade_classe_1_et
    )
    data["rejeicao_ilustrativa_070"] = data.confianca_et.lt(.7)

    groups = (data.groupby(["Classe", "Condicao_solo_binaria"], as_index=False)
              .agg(leituras=("Classe", "size"), vasos=("Vaso_id", "nunique"),
                   coletas_com_alguma_leitura=("Coleta", "nunique"),
                   erros_et=("erro_et", "sum"),
                   leituras_rejeitadas_exemplo_070=("rejeicao_ilustrativa_070", "sum")))
    groups["taxa_erro_et"] = groups.erros_et / groups.leituras
    groups["taxa_rejeicao_exemplo_070"] = groups.leituras_rejeitadas_exemplo_070 / groups.leituras
    groups.to_csv(OUT / "quatro_grupos_leituras.csv", index=False)

    collections = (data.groupby(["Dia", "Classe", "Coleta", "Vaso_id"], as_index=False)
                   .agg(leituras=("Classe", "size"),
                        leituras_solo_seco=("Condicao_solo_binaria", "sum"),
                        indice_solo_mediano=("Soil_indice_0_1", "median"),
                        temperatura_mediana_C=("Temp_C", "median"),
                        pressao_mediana_kPa=("Pres_kPa", "median"),
                        erros_et=("erro_et", "sum")))
    collections["condicao_solo_predominante"] = (
        collections.leituras_solo_seco * 2 >= collections.leituras
    ).astype(int)
    collections["taxa_erro_et"] = collections.erros_et / collections.leituras
    collections.to_csv(OUT / "31_coletas_ambiente_e_erros.csv", index=False)

    pairs = []
    for day, block in collections.groupby("Dia"):
        inoculated = block.loc[block.Classe.eq(0)]
        control = block.loc[block.Classe.eq(1)]
        for (_, a), (_, b) in product(inoculated.iterrows(), control.iterrows()):
            if a.condicao_solo_predominante != b.condicao_solo_predominante:
                continue
            delta_temp = abs(a.temperatura_mediana_C - b.temperatura_mediana_C)
            delta_pressure = abs(a.pressao_mediana_kPa - b.pressao_mediana_kPa)
            delta_soil = abs(a.indice_solo_mediano - b.indice_solo_mediano)
            pairs.append({
                "dia": int(day), "condicao_solo_predominante": int(a.condicao_solo_predominante),
                "coleta_inoculada": a.Coleta, "coleta_controle": b.Coleta,
                "vaso_inoculado": a.Vaso_id, "vaso_controle": b.Vaso_id,
                "temp_inoculado_C": a.temperatura_mediana_C,
                "temp_controle_C": b.temperatura_mediana_C,
                "delta_temp_C": delta_temp,
                "pressao_inoculado_kPa": a.pressao_mediana_kPa,
                "pressao_controle_kPa": b.pressao_mediana_kPa,
                "delta_pressao_kPa": delta_pressure,
                "solo_inoculado_indice": a.indice_solo_mediano,
                "solo_controle_indice": b.indice_solo_mediano,
                "delta_indice_solo": delta_soil,
                "proximidade_ilustrativa": int(
                    delta_temp <= 3 and delta_pressure <= .05 and delta_soil <= .05
                ),
            })
    pairs = pd.DataFrame(pairs).sort_values(
        ["dia", "delta_temp_C", "delta_pressao_kPa", "delta_indice_solo"]
    )
    assert len(collections) == 31 and len(pairs) == 39
    pairs.to_csv(OUT / "39_pares_mesmo_dia_e_solo.csv", index=False)

    rejection = (data.groupby(["Classe", "Condicao_solo_binaria", "rejeicao_ilustrativa_070"],
                              as_index=False)
                 .agg(leituras=("Classe", "size"), erros_et=("erro_et", "sum")))
    rejection.to_csv(OUT / "rejeicao_ilustrativa_070.csv", index=False)

    readme = """Auditoria da base de 52.486 leituras (31 coletas, dez vasos).

Classe 0 = grupo inoculado; classe 1 = grupo controle.
Condicao_solo_binaria: 1 = seco, 0 = molhado, conforme regra ja usada.
O indice do solo e operacional (0 a 1), nao percentual fisico de agua.
Temperatura e pressao sao as colunas Temp_C e Pres_kPa.
Nao ha coluna de umidade relativa do ar nesta base.

quatro_grupos_leituras.csv: contagens e erros do ET MQ+ambiente por grupo/solo.
31_coletas_ambiente_e_erros.csv: medianas por coleta, sem dar peso maior a
coletas longas. Duas coletas controle do dia 13 tem algumas leituras em
ambas as condicoes do solo; a coluna predominante define a coleta.
39_pares_mesmo_dia_e_solo.csv: todas as combinacoes de coletas de grupos
opostos no mesmo dia e com a mesma condicao predominante. As diferencas
ambientais usam medianas das coletas. A marca 'proximidade_ilustrativa'
usa tolerancias arbitrarias de 3 C, 0,05 kPa e 0,05 no indice do solo;
ela nao define equivalencia cientifica nem representa pareamento causal.
rejeicao_ilustrativa_070.csv: apenas um exemplo descritivo que rejeita
leituras quando max(P(classe 0), P(classe 1)) < 0,70, usando probabilidades
LOSO do ET MQ+ambiente. O limiar foi observado apos o teste, nao calibrado
em validacao interna. 'Rejeitado' nao significa uma terceira classe ou
ausencia de rotulo biologico. Nao usar como desempenho validado.

As leituras de uma mesma coleta e de um mesmo vaso sao dependentes.
"""
    (OUT / "LEIA-ME.txt").write_text(readme, encoding="utf-8")
    print(groups.to_string(index=False))
    print("Coletas:", len(collections), "pares no mesmo dia/solo:", len(pairs))
    print("Pares proximos (criterio ilustrativo):", int(pairs.proximidade_ilustrativa.sum()))
    print("Arquivos:", OUT)


if __name__ == "__main__":
    main()
