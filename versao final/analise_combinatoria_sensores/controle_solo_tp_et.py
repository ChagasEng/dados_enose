"""Controle ambiental e efeito incremental da inclusão do solo binário."""
from nested_mq_solo_tp import data,OUT,base,core,np,pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils.class_weight import compute_sample_weight

if __name__=='__main__':
    rows=[]
    for n in (55946,63492):
        d=data(n)
        x=d[['Condicao_solo_binaria','Temp_C','Pres_kPa']]
        y=d.Classe
        print(n,pd.crosstab(y,d.Condicao_solo_binaria))
        p=np.full(n,np.nan)
        for tr,te in LeaveOneGroupOut().split(x,y,d.Vaso_id):
            assert set(d.Vaso_id.iloc[tr]).isdisjoint(d.Vaso_id.iloc[te])
            m=base.extra_trees_model().set_params(n_jobs=3)
            m.fit(x.iloc[tr],y.iloc[tr],sample_weight=compute_sample_weight('balanced',y.iloc[tr]))
            p[te]=m.predict_proba(x.iloc[te])[:,1]
        assert np.isfinite(p).all()
        t=d[['origem','Classe','Vaso_id','Coleta','Condicao_solo_binaria']].assign(probabilidade_classe_1=p,predicao=(p>=.5).astype(int))
        if n==55946:
            old=pd.read_csv(base.OUT/'predicoes_ambiente_et.csv')
            np.testing.assert_allclose(p,old.probabilidade_classe_1,atol=1e-10,rtol=0)
        t.to_csv(OUT/f'controle_solo_tp_et_{n}.csv',index=False)
        rows.append(base.summarize(t,'et','solo_tp'))
    print(rows)
    pd.DataFrame(rows).to_csv(OUT/'controle_ambiental.csv',index=False)
