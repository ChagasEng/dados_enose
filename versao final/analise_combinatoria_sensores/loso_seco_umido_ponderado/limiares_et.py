from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
root=Path(__file__).resolve().parent
out=root/'abstencao_et'
out.mkdir(exist_ok=True)
metrics=pd.read_csv(root/'metricas.csv')
scenarios={'mq_temp':'Cinco MQ + temperatura','mq':'Cinco MQ'}
soils={33775:'seco',22171:'úmido'}
labels={33775:'seco',22171:'umido'}
levels=[50,60,62,64,66,67,68,69,70,72,74,76,78,80]
def fmt(n,p=0):
    return f'{n:,.{p}f}'.translate(str.maketrans(',.','.,'))
def pc(x,p=3):return fmt(100*x,p)
def stats(t,k):
    a=t.conf.ge(k/100)
    e=t.erro
    b=int(a.sum())
    err=int((e&a).sum())
    rej=int((e&~a).sum())
    okrej=int((~e&~a).sum())
    assert err+rej==e.sum() and b+rej+okrej==len(t)
    return dict(limiar=k,total=len(t),classificadas=b,acertos=b-err,erros=err,indeterminadas=len(t)-b,
      cobertura=b/len(t),acuracia=(b-err)/b if b else np.nan,taxa_erro=err/b if b else np.nan,
      erros_rejeitados=rej,acertos_rejeitados=okrej,fracao_erros_rejeitados=rej/e.sum() if e.sum() else np.nan)
rows=[];sub=[];summary=[]
for s in scenarios:
 for n in soils:
    d=pd.read_csv(root/f'predicoes_{n}_{s}.csv',float_precision='round_trip')
    assert d.origem.nunique()==len(d)==n and d.fold.nunique()==10 and d.groupby('Vaso_id').fold.nunique().max()==1
    assert d.p1_et.between(0,1).all()
    d['conf']=np.maximum(d.p1_et,1-d.p1_et)
    d['erro']=d.p1_et.ge(.5).ne(d.Classe)
    m=metrics[(metrics.base==n)&(metrics.modelo=='et')&(metrics.cenario==s)].iloc[0]
    assert (~d.erro).sum()==m.acertos
    meta=dict(solo=soils[n],cenario=s)
    for k in range(50,101):
        v=stats(d,k)
        if v['classificadas']:
            rows.append(dict(**meta,**v))
        if k in [50,68,67,82]:
            for col in ['Classe','Vaso_id']:
                for group,t in d.groupby(col):
                    sub.append(dict(**meta,grupo=col,id=group,**stats(t,k)))
    # Inspect every distinct score, keeping ties together.
    z=d.groupby('conf').erro.agg(['sum','size']).sort_index(ascending=False).cumsum()
    ok=z[z['sum']*200<=z['size']]
    best=ok.iloc[-1]
    summary.append(dict(**meta,limiar_exato=ok.index[-1],cobertura_max_erro_05=best['size']/n,
        erros=int(best['sum']),classificadas=int(best['size']),min_erro_cobertura_80=(z['sum']/z['size'])[z['size']>.8*n].min()))
df=pd.DataFrame(rows)
details=pd.DataFrame(sub)
sm=pd.DataFrame(summary)
print(sm.to_string(index=False))
with pd.ExcelWriter(out/'limiares.xlsx',engine='openpyxl') as wr:
 for name,frame in [('Limiar 68',df[df.limiar==68]),('Todos os limiares',df),('Por classe e vaso',details),('Escores distintos',sm)]:
    frame.to_excel(wr,sheet_name=name,index=False)
    ws=wr.sheets[name]
    ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
    for i,key in enumerate(frame.columns,1):
        ws.column_dimensions[get_column_letter(i)].width=max(len(key)+5,19)
        for cell in ws[get_column_letter(i)]:
            if cell.row==1:
                cell.font=Font(bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='14354B')
            else:
                if cell.row%2==0: cell.fill=PatternFill('solid',fgColor='E9F3F5')
                if frame[key].dtype.kind=='f':cell.number_format='0.000%' if key!='limiar_exato' else '0.000000%'
                if key=='limiar': cell.number_format='0"%"'
df.to_csv(out/'limiares.csv',index=False)
def table(s,n):
    part=df[(df.solo==soils[n])&(df.cenario==s)].set_index('limiar')
    extra=82 if s=='mq_temp' and n==33775 else 93 if s=='mq' and n==33775 else 73 if s=='mq' else 67
    lines=[]
    for k in sorted(set(levels+[extra])):
        v=part.loc[k]
        lines.append([('Sem abstenção' if k==50 else str(k)+'%'),*[fmt(v[a]) for a in ('classificadas','acertos','indeterminadas','erros')],pc(v.cobertura,2),pc(v.acuracia)])
    return lines
header=['Limiar','Classificadas','Acertos','Indeterminadas','Erros','Cobertura (%)','Acurácia (%)']
def tex(s,n):
    tag=labels[n]+('_mq' if s=='mq' else '')
    if s=='mq_temp' and n==33775:tag='principal'
    lab='tab:limiares_confianca'+('' if tag=='principal' else '_'+tag)
    a=[r'\begin{table}[H]',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',
       r'\caption{Classificação seletiva do \textit{Extra Trees} em solo '+soils[n]+' com '+scenarios[s].lower()+'. A cobertura considera as '+fmt(n)+' leituras e a acurácia considera apenas as classificadas.}',
       r'\label{'+lab+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{lrrrrrr}',r'\toprule',
       ' & '.join(header).replace('%',r'\%')+r' \\',r'\midrule']
    for row in table(s,n):
        bold=row[0]=='68%'
        row=[v.replace('%',r'\%') for v in row]
        if bold:row=[r'\textbf{'+v+'}' for v in row]
        a.append(' & '.join(row)+r' \\')
    return '\n'.join(a+[r'\bottomrule',r'\end{tabular}}',r'\end{table}','']).replace('cinco mq','cinco MQ')
with PdfPages(out/'limiares.pdf') as pdf:
 for s in scenarios:
    for n in soils:
        fig=plt.figure(figsize=(8.27,11.69))
        def txt(x,y,t,size=10,b=False,c='#123449'):
            fig.text(x,y,t,fontsize=size,color=c,weight='bold' if b else 'normal')
        txt(.064,.934,'EXTRA TREES    /    LOSO POR VASO    /    PESOS POR CLASSE',10,True,'#007469')
        txt(.064,.881,'Solo '+soils[n]+'   /   '+scenarios[s].replace('Cinco','5'),19,True)
        v=df[(df.solo==soils[n])&(df.cenario==s)&(df.limiar==68)].iloc[0]
        txt(.064,.838,f'Limiar de 68%    •    {fmt(v.acertos)} acertos em {fmt(v.classificadas)} decisões    •    {fmt(v.erros)} erros',11,True)
        ax=fig.add_axes([.048,.254,.904,.545]);ax.axis('off')
        h=['Limiar','Classif.','Acertos','Indeterm.','Erros','Cobertura\n(%)','Acurácia\n(%)']
        tab=ax.table(cellText=table(s,n),colLabels=h,cellLoc='right',colLoc='right',colWidths=[.205,.132,.13,.14,.09,.15,.153],bbox=[0,0,1,1])
        tab.auto_set_font_size(False);tab.set_fontsize(9)
        for (i,j),cell in tab.get_celld().items():
            cell.set_linewidth(0)
            cell.set_facecolor('#14354B' if not i else '#D1EEE7' if i==7 else '#F0F5F7' if i%2 else 'white')
            cell.set_text_props(color='white' if not i else '#123449',weight='bold' if i in [0,7] else 'normal')
            if j==0:cell.set_text_props(ha='left')
        txt(.064,.21,'Como interpretar a abstenção',11,True,'#007469')
        for i,line in enumerate([
           'A cobertura indica a fração das leituras que receberam uma decisão. A acurácia usa só essas decisões.',
           f'A 68%, ficaram indeterminadas {fmt(v.indeterminadas)} leituras, incluindo {fmt(v.erros_rejeitados)} erros e {fmt(v.acertos_rejeitados)} acertos originais.',
           'O escore é o maior valor entre as duas classes. A análise é exploratória, sem calibração adicional.',
           'O destaque de 68% permite comparar as condições. Os dias de coleta diferem entre seco e úmido.']):
            txt(.064,.18-i*.025,line,9)
        pdf.savefig(fig);plt.close(fig)
for s in scenarios:
    (out/f'tabelas_{s}.tex').write_text('\n'.join(tex(s,n) for n in soils),encoding='utf8')
t=(out/'modelo.txt').read_text(encoding='utf-8-sig')
(out/'classificacao_seletiva.tex').write_text(t.replace('% SECO',tex('mq_temp',33775)).replace('% UMIDO',tex('mq_temp',22171)),encoding='utf8')
from openpyxl import load_workbook
from pypdf import PdfReader
from zipfile import ZipFile,ZIP_DEFLATED
pages=PdfReader(out/'limiares.pdf').pages
assert len(pages)==4 and all('68%' in p.extract_text() for p in pages)
assert load_workbook(out/'limiares.xlsx').worksheets[0].max_row==5
for s in scenarios:
    for n in soils:
        raw=[np.load(root/'partes'/f'{n}_{s}_{i}.npz') for i in range(10)]
        p=np.empty(n)
        for a in raw:
            p[a['idx']]=a['p'][:,0]
            a.close()
        d=pd.read_csv(root/f'predicoes_{n}_{s}.csv',float_precision='round_trip')
        np.testing.assert_array_equal(p,d.p1_et)
        for v in df[(df.solo==soils[n])&(df.cenario==s)].itertuples():
            keep=(p>=v.limiar/100)|((1-p)>=v.limiar/100)
            assert keep.sum()==v.classificadas and ((p[keep]>=.5)==d.Classe.values[keep]).sum()==v.acertos
with ZipFile(out/'abstencao_et.zip','w',ZIP_DEFLATED) as z:
    for f in out.iterdir():
        if f.suffix!='.zip':z.write(f,'abstencao_et/'+f.name)
    for f in [Path(__file__),root/'metricas.csv',*root.glob('predicoes_*.csv')]:
        z.write(f,f.name)
    for n in soils:
        for s in scenarios:
            for i in range(10):
                f=root/'partes'/f'{n}_{s}_{i}.npz'
                z.write(f,'partes/'+f.name)
with ZipFile(out/'abstencao_et.zip') as z:assert z.testzip() is None
print('OK')
