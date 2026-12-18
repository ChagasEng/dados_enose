"""Sensibilidade do Extra Trees por solo e controle com temperatura isolada."""
from loso_seco_umido import *
from sklearn.model_selection import LeaveOneGroupOut

def evaluate(job):
    sample,feature=job
    d=pd.read_csv(base.DATASET)
    d['origem']=d.index
    if sample!='completa':
        d=d.loc[~d.Coleta.isin(pd.read_csv(base.EXCLUDED).Coleta)].copy()
    d['Vaso_id']=base.vessel_id(d)
    med=d.groupby('Coleta').Soil.transform('median')
    d['seco']=d.Soil_indice_0_1.le(.4) if sample=='por_leitura' else med.le(d.Soil.min()+.4*(d.Soil.max()-d.Soil.min()))
    x=['Temp_C'] if feature=='temp' else FEATURES[feature]
    d['p1']=np.nan
    for tr,te in LeaveOneGroupOut().split(d,d.Classe,d.Vaso_id):
        train,test=d.iloc[tr],d.iloc[te]
        if sample!='por_leitura':
            cutoff=train.Soil.min()+.4*(train.Soil.max()-train.Soil.min())
            assert d.seco.equals(med.le(cutoff))
        for flag in (True,False):
            fit=train[train.seco.eq(flag)]
            hold=test[test.seco.eq(flag)]
            assert fit.Vaso_id.nunique()==9 and hold.Vaso_id.nunique()==1 and set(fit.Vaso_id).isdisjoint(hold.Vaso_id)
            m=base.extra_trees_model().set_params(n_jobs=1)
            m.fit(fit[x],fit.Classe,sample_weight=compute_sample_weight('balanced',fit.Classe))
            d.loc[hold.index,'p1']=m.predict_proba(hold[x])[:,1]
    assert d.p1.notna().all()
    d['predicao']=d.p1.ge(.5).astype(int)
    d[['origem','Vaso_id','Coleta','Classe','seco','p1','predicao']].to_csv(OUT/f'et_{sample}_{feature}.csv',index=False)
    return [dict(criterio=sample,solo='seco' if flag else 'umido',**base.summarize(b,'et',feature)) for flag,b in d.groupby('seco')]

if __name__=='__main__':
    jobs=[(a,b) for a in ['completa','por_leitura'] for b in FEATURES]+[('filtrada','temp')]
    with ProcessPoolExecutor(5) as pool:
        df=pd.DataFrame([r for rows in pool.map(evaluate,jobs) for r in rows])
    df.to_csv(OUT/'sensibilidade_et.csv',index=False)
    print(df.to_string(index=False))
