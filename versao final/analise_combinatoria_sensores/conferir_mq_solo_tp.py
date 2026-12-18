"""Conferência independente das predições de teste e do cenário MQ anterior."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
out=root/'nested_mq_solo_tp_ponderado'
d=pd.read_csv(root.parent/'06_07_melhor_modelo/dados/dataset_melhor_modelo_sensores_corrigidos.csv')
exc=pd.read_csv(root/'validacao_sem_cinco_coletas/coletas_excluidas.csv').Coleta
for n in [55946,63492]:
    a=d.loc[~d.Coleta.isin(exc)].reset_index(drop=True) if n==55946 else d
    y=a.Classe.values
    for s in ['mq','mq_solo_tp']:
        p=np.full((n,6),np.nan)
        for i in range(10):
            with np.load((root/'nested_mq_tp_ponderado' if s=='mq' else out)/'partes'/f'{n}_{s}_{i}.npz') as f:
                idx=f['idx']
                assert np.isnan(p[idx]).all() and len(a.loc[idx,['Vaso','Classe']].drop_duplicates())==1
                assert not set(a.loc[idx].Coleta)&set(a.drop(idx).Coleta)
                p[idx]=f['p']
        assert np.isfinite(p).all()
        if n==55946:
            code='mq' if s=='mq' else 'mq_ambiente'
            for i,m in enumerate(['et','rf','tcn','mlp','knn','ensemble']):
                old=pd.read_csv(root/'loso_55946_ponderado_solo_binario'/f'predicoes_{code}_{m}.csv')
                np.testing.assert_allclose(p[:,i],old.probabilidade_classe_1,atol=1e-10,rtol=0)
        print(n,s,((p>=.5)==y[:,None]).mean(axis=0))
        path=out/f'predicoes_{n}_{s}.csv'
        if path.exists():
            r=pd.read_csv(path)
            np.testing.assert_allclose(p,r.filter(regex='^p1_').values[:,:6],atol=1e-10)
            selections=pd.read_csv(out/'selecao.csv')
            for row in selections[(selections.base==n)&(selections.cenario==s)].itertuples():
                t=r.loc[r.Vaso_id==row.externo]
                assert len(t)>0 and t.p1_nested.equals(t['p1_'+row.selecionado])
