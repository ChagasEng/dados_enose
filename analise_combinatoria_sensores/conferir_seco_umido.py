from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import balanced_accuracy_score
from openpyxl import load_workbook
from pypdf import PdfReader
root=Path(__file__).resolve().parent
out=root/'loso_seco_umido_ponderado'
d=pd.read_csv(root.parent/'06_07_melhor_modelo/dados/dataset_melhor_modelo_sensores_corrigidos.csv')
d=d[~d.Coleta.isin(pd.read_csv(root/'validacao_sem_cinco_coletas/coletas_excluidas.csv').Coleta)]
med=d.groupby('Coleta').Soil_indice_0_1.transform('median')
results=pd.read_csv(out/'metricas.csv')
sel=pd.read_csv(out/'selecao.csv')
w=pd.read_csv(out/'pesos.csv')
assert len(w)==110 and len(sel)==40 and len(results)==28
np.testing.assert_allclose(w.w0*w.n0,w.w1*w.n1)
np.testing.assert_allclose(w.tcn_w0*w.janelas0,w.tcn_w1*w.janelas1)
for n in [33775,22171]:
 a=d[med.le(.4) if n==33775 else med.gt(.4)]
 for s in ['mq','mq_temp']:
    r=pd.read_csv(out/f'predicoes_{n}_{s}.csv')
    np.testing.assert_array_equal(r.origem,a.index)
    assert r.fold.nunique()==10 and r.groupby('Vaso_id').fold.nunique().max()==1
    assert r.groupby('fold').Vaso_id.nunique().max()==1 and r.groupby('Coleta').fold.nunique().max()==1
    for m in ['et','rf','tcn','mlp','knn','ensemble','nested']:
        v=results.query('base==@n and cenario==@s and modelo==@m').iloc[0]
        pred=(r['p1_'+m]>=.5).astype(int)
        assert int(pred.eq(r.Classe).sum())==v.acertos
        assert np.isclose(balanced_accuracy_score(r.Classe,pred),v.acuracia_balanceada)
    for row in sel.query('base==@n and cenario==@s').itertuples():
        t=r[r.Vaso_id==row.externo]
        assert len(t)>0 and t.p1_nested.equals(t['p1_'+row.selecionado])
for f in out.glob('tabela*.tex'):
    t=f.read_text(encoding='utf-8')
    assert t.count('{')==t.count('}') and t.count(' & ')==(52 if 'seis' in f.name else 60)
assert len(load_workbook(out/'resultados.xlsx').sheetnames)==6
pages=PdfReader(out/'comparacao_loso.pdf').pages
assert len(pages)==3 and all('temperatura' in page.extract_text() for page in pages)
print('OK',w.limiar_bruto.min(),w.limiar_bruto.max())
print(sel.groupby(['solo','cenario','selecionado']).size())
