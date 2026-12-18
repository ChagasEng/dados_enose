"""LOSO ponderado com solo binário, temperatura e pressão."""
from pathlib import Path
import hashlib,time
import nested_mq_tp as core
from nested_mq_tp import np,pd,base,GROUPS,SIZES,MODELS,MQ,ProcessPoolExecutor,as_completed

OUT=Path(__file__).resolve().parent/'nested_mq_solo_tp_ponderado'
FEATURES={'mq':MQ,'mq_solo_tp':MQ+['Condicao_solo_binaria','Temp_C','Pres_kPa']}
core.FEATURES.update(FEATURES)
original_data=core.data

@core.lru_cache(None)
def data(n):
    # Antes de carregar a base, a verificação original usa as colunas contínuas.
    d=original_data(n).copy()
    assert d.Soil_indice_0_1.notna().all()
    d['Condicao_solo_binaria']=d.Soil_indice_0_1.le(.4).astype(np.int8)
    assert set(d.Condicao_solo_binaria)=={0,1}
    return d

def file(n,s,g):
    folder=core.OUT if s=='mq' else OUT
    return folder/'partes'/f"{n}_{s}_{'-'.join(map(str,g))}.npz"

core.data=data
core.file=file

def run(n,s,g):
    if s=='mq':
        core.run(n,s,g)
        return
    # Mesmo ajuste dos modelos, com assinatura que inclui a definição do solo.
    d=data(n)
    mask=d.fold.isin(g)
    tr,te=d[~mask],d[mask]
    assert set(tr.Vaso_id).isdisjoint(te.Vaso_id) and set(tr.Coleta).isdisjoint(te.Coleta)
    x=FEATURES[s]
    path=file(n,s,g)
    sig=hashlib.sha256(pd.util.hash_pandas_object(d[x+['fold','Classe','Coleta','Tempo']]).values.tobytes()+Path(__file__).read_bytes()).hexdigest()
    if path.exists():
        with np.load(path) as a:
            if a['sig']==sig: return
    scores=[]
    with core.threadpool_limits(1):
        for name in base.MEMBERS:
            if name in ('et','rf'):
                m=base.extra_trees_model().set_params(n_jobs=1) if name=='et' else core.RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=1)
                m.fit(tr[x],tr.Classe,sample_weight=core.compute_sample_weight('balanced',tr.Classe))
                p=m.predict_proba(te[x])[:,1]
            else:
                p=base.probabilities(name,tr,te,x)
            assert len(p)==len(te) and np.all((p>=0)&(p<=1))
            scores.append(p)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,sig=sig,idx=te.index.values,p=np.column_stack(scores+[np.mean(scores,axis=0)]))
    tmp.replace(path)

if __name__=='__main__':
    for folder in (OUT,core.OUT):
        (folder/'partes').mkdir(exist_ok=True,parents=True)
    start=time.time()
    with ProcessPoolExecutor(18) as pool:
        jobs={pool.submit(run,n,s,g):(n,s,g) for s in reversed(FEATURES) for g in GROUPS for n in SIZES}
        for k,f in enumerate(as_completed(jobs),1):
            f.result()
            print(k,jobs[f],round(time.time()-start,1),flush=True)
