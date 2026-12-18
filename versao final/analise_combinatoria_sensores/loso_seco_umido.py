"""Execute com o Python do projeto. Uma tarefa por conjunto de vasos retidos."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import itertools, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import numpy as np
import pandas as pd
import rodar_loso_55946_ponderado as base
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from sklearn.neighbors import KNeighborsClassifier

OUT=Path(__file__).resolve().parent/'loso_seco_umido_ponderado'
MQ=['MQ2','MQ3','MQ8','MQ135','MQ138']
FEATURES={'mq':MQ,'mq_temp':MQ+['Temp_C']}
MODELS=(*base.MEMBERS,'ensemble')
SIZES=(33775,22171)
GROUPS=list(itertools.combinations(range(10),1))+list(itertools.combinations(range(10),2))

@lru_cache(None)
def full():
    d=pd.read_csv(base.DATASET)
    d['origem']=d.index
    d=d.loc[~d.Coleta.isin(pd.read_csv(base.EXCLUDED).Coleta)].copy()
    d['Vaso_id']=base.vessel_id(d)
    d['fold']=pd.factorize(d.Vaso_id,sort=True)[0]
    d['mediana']=d.groupby('Coleta').Soil.transform('median')
    assert len(d)==55946 and d.Coleta.nunique()==31
    assert d.groupby('Coleta').fold.nunique().max()==1
    assert not d.duplicated(['Coleta','Tempo']).any() and np.isfinite(d[FEATURES['mq_temp']+['Soil']]).all().all()
    return d

def limit(g):
    d=full()
    soil=d.loc[~d.fold.isin(g),'Soil']
    return soil.min()+.4*(soil.max()-soil.min())

@lru_cache(None)
def data(n):
    d=full()
    dry=d.mediana.le(limit((0,)))
    # Check every split using only the training pots to obtain the threshold.
    for g in GROUPS:
        assert d.mediana.le(limit(g)).equals(dry)
    part=d.loc[dry if n==33775 else ~dry].copy()
    assert len(part)==n and part.fold.nunique()==10
    assert part.groupby('Classe').Vaso_id.nunique().tolist()==[5,5]
    return part.reset_index(drop=True)

def file(n,s,g):
    return OUT/'partes'/f"{n}_{s}_{'-'.join(map(str,g))}.npz"

def run(n,s,g):
    d=data(n)
    mask=d.fold.isin(g)
    tr,te=d[~mask],d[mask]
    assert set(tr.Vaso_id).isdisjoint(te.Vaso_id) and set(tr.Coleta).isdisjoint(te.Coleta)
    path=file(n,s,g)
    x=FEATURES[s]
    sig=hashlib.sha256(pd.util.hash_pandas_object(d[x+['fold','Classe','Coleta','Tempo']]).values.tobytes()+Path(__file__).read_bytes()).hexdigest()
    if path.exists():
        with np.load(path) as a:
            if a['sig']==sig: return
    scores=[]
    with threadpool_limits(1):
        for name in base.MEMBERS:
            if name in ('et','rf'):
                m=base.extra_trees_model().set_params(n_jobs=1) if name=='et' else RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=1)
                m.fit(tr[x],tr.Classe,sample_weight=compute_sample_weight('balanced',tr.Classe))
                p=m.predict_proba(te[x])[:,1]
            else:
                p=base.probabilities(name,tr,te,x)
            assert len(p)==len(te) and np.all((p>=0)&(p<=1))
            scores.append(p)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,sig=sig,idx=te.index.values,p=np.column_stack(scores+[np.mean(scores,axis=0)]))
    tmp.replace(path)

if __name__=='__main__':
    (OUT/'partes').mkdir(exist_ok=True,parents=True)
    start=time.time()
    with ProcessPoolExecutor(18) as pool:
        jobs={pool.submit(run,n,s,g):(n,s,g) for g in GROUPS for n in SIZES for s in FEATURES}
        for k,f in enumerate(as_completed(jobs),1):
            f.result()
            print(k,jobs[f],round(time.time()-start,1),flush=True)
