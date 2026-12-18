from nested_mq_tp import data,OUT,base,compute_sample_weight,np,pd
from sklearn.model_selection import LeaveOneGroupOut
for n in (55946,63492):
 d=data(n)
 x=d[['Temp_C','Pres_kPa']]
 y=d.Classe
 p=np.full(n,np.nan)
 for tr,te in LeaveOneGroupOut().split(x,y,d.Vaso_id):
  m=base.extra_trees_model().set_params(n_jobs=16)
  m.fit(x.iloc[tr],y.iloc[tr],sample_weight=compute_sample_weight('balanced',y.iloc[tr]))
  p[te]=m.predict_proba(x.iloc[te])[:,1]
 assert np.isfinite(p).all()
 t=d[['origem','Classe','Vaso_id','Coleta']].assign(probabilidade_classe_1=p,predicao=(p>=.5).astype(int))
 t.to_csv(OUT/f'controle_tp_et_{n}.csv',index=False)
 print(base.summarize(t,'et','tp'))
