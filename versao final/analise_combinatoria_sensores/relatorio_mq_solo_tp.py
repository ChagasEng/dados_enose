"""Relatório de LOSO externo e seleção de modelo em LOSO interno por cenário."""
from nested_mq_solo_tp import OUT, MODELS, FEATURES, SIZES, GROUPS, data, file, base
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from avaliar_rf_tcn_sem_quatro_coletas import WINDOW, STRIDE

names=dict(zip((*MODELS,'nested'),['Extra Trees','Random Forest','TCN','MLP (ANN)','k-NN','Ensemble','Seleção interna']))
scenarios={'mq':'Cinco sensores MQ','mq_solo_tp':'Cinco sensores MQ + solo binário, temperatura e pressão'}
keys=['acuracia','acuracia_balanceada','recall_classe_0','f1_macro']
scores,selection,weights,by_vessel=[],[],[],[]
def evaluate(d,p,n,s,subset):
    for i,m in enumerate(names):
        y=d.Classe.to_numpy()
        z=(p[:,i]>=.5).astype(int)
        a,b,c,e=confusion_matrix(y,z,labels=[0,1]).ravel().tolist()
        result=base.summarize(pd.DataFrame({'Classe':y,'predicao':z}),m,s)
        check=[(a+e)/len(d),(a/(a+b)+e/(e+c))/2,a/(a+b),a/(2*a+b+c)+e/(2*e+b+c)]
        np.testing.assert_allclose(check,[result[k] for k in keys])
        scores.append(dict(base=n,teste=subset,**result,n00=a,n01=b,n10=c,n11=e))
        if subset=='todos':
            for j,block in d.groupby('fold'):
                ix=block.index
                by_vessel.append(dict(base=n,cenario=s,modelo=m,vaso=block.Vaso_id.iloc[0],
                    classe=int(y[ix[0]]),n=len(ix),acertos=int((y[ix]==z[ix]).sum()),
                    acuracia=float((y[ix]==z[ix]).mean())))

def analyze(n,s):
    d=data(n)
    folds=d.fold.values
    y=d.Classe.values
    ext=np.full((n,len(MODELS)),np.nan)
    inner=np.full((10,10,len(MODELS)),np.nan)
    pots=d.groupby('fold').Vaso_id.first().tolist()
    labels=d.groupby('fold').Classe.first().to_numpy()
    for g in GROUPS:
        with np.load(file(n,s,g)) as a:
            ix,p=a['idx'],a['p']
        np.testing.assert_array_equal(ix,np.flatnonzero(np.isin(folds,g)))
        assert p.shape==(len(ix),6) and np.all((0<=p)&(p<=1))
        np.testing.assert_allclose(p[:,5],p[:,:5].mean(axis=1))
        if s=='mq':
            tr=d.loc[~d.fold.isin(g)]
            cnt=tr.groupby('Classe').size().values
            lens=tr.groupby(['Classe','Coleta']).size()
            windows=(1+np.ceil((lens-WINDOW).clip(lower=0)/STRIDE)).groupby(level=0).sum().values.astype(int)
            weights.append(dict(base=n,retidos=' / '.join(pots[j] for j in g),
                vasos_treino=10-len(g),n0=cnt[0],n1=cnt[1],w0=sum(cnt)/(2*cnt[0]),w1=sum(cnt)/(2*cnt[1]),
                janelas0=windows[0],janelas1=windows[1],tcn_w0=sum(windows)/(2*windows[0]),tcn_w1=sum(windows)/(2*windows[1])))
        if len(g)==1:
            ext[ix]=p
        else:
            for outer,j in (g,g[::-1]):
                use=folds[ix]==j
                inner[outer,j]=((p[use]>=.5)==y[ix[use],None]).mean(axis=0)
    assert np.isfinite(ext).all()
    chosen=np.full(n,np.nan)
    for outer in range(10):
        valid=np.arange(10)!=outer
        assert np.isfinite(inner[outer,valid]).all() and np.isnan(inner[outer,outer]).all()
        crit=np.mean([inner[outer,valid & (labels==k)].mean(axis=0) for k in [0,1]],axis=0)
        winner=int(np.argmax(crit))
        use=folds==outer
        chosen[use]=ext[use,winner]
        selection.append(dict(base=n,cenario=s,externo=pots[outer],selecionado=MODELS[winner],**dict(zip(MODELS,crit))))
    assert np.isfinite(chosen).all()
    p=np.column_stack([ext,chosen])
    result=d[['origem','Coleta','Tempo','Vaso_id','Classe','fold','excluida']].copy()
    result['fold']+=1
    result[['p1_'+m for m in names]]=p
    result.to_csv(OUT/f'predicoes_{n}_{s}.csv',index=False)
    evaluate(d,p,n,s,'todos')
    if n==63492:
        for flag,desc in [(False,'comuns'),(True,'excluidas')]:
            mask=d.excluida.eq(flag)
            evaluate(d[mask],p[mask],n,s,desc)
    return result

def calculate():
    for s in FEATURES:
        small,large=[analyze(n,s) for n in SIZES]
        pd.testing.assert_frame_equal(small.iloc[:,:7],large.loc[~large.excluida].iloc[:,:7].reset_index(drop=True))
    df=pd.DataFrame(scores)
    totals=df[df.teste=='todos']
    changes=[]
    for s in FEATURES:
        for m in names:
            part=df[(df.cenario==s)&(df.modelo==m)]
            f,b,common,excluded=[row for _,row in part.iterrows()]
            assert (f.n,b.n,common.n,excluded.n)==(55946,63492,55946,7546)
            for k in keys:
                changes.append(dict(cenario=s,modelo=m,metrica=k,completa=b[k],filtrada=f[k],
                    comuns_treino_completo=common[k],excluidas=excluded[k],delta_pp=100*(f[k]-b[k]),
                    mudanca_teste_pp=100*(common[k]-b[k]),mudanca_treino_pp=100*(f[k]-common[k])))
    for label,frame in [('metricas',df),('selecao',pd.DataFrame(selection)),('pesos',pd.DataFrame(weights)),
                        ('por_vaso',pd.DataFrame(by_vessel)),('impacto',pd.DataFrame(changes))]:
        frame.to_csv(OUT/(label+'.csv'),index=False)
    return totals
def pct(x):
    return f'{x*100:.2f}'.replace('.',',')

def latex(df,n,include_nested=True):
    tag='tab:loso_modelos' if n==55946 else 'tab:loso_completa'
    desc='55.946 leituras (26.342 inoculadas e 29.604 controles)' if n==55946 else '63.492 leituras antes das cinco exclusões'
    lines=[r'% Pacotes necessários no preâmbulo: float, booktabs, tabularx e array.',
           r'\begin{table}[H]',r'\centering',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',
           r'\caption{Desempenho por leitura na validação LOSO por vaso com '+desc+
           r' e ponderação de classes no treino. Os sensores MQ-2, MQ-3, MQ-8, MQ-135 e MQ-138 foram avaliados isoladamente e com condição binária do solo (1 para seco e 0 para úmido), temperatura e pressão.}',
           r'\label{'+tag+'}',r'\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{2.95cm}*{4}{>{\centering\arraybackslash}X}@{}}',
           r'\toprule',r'Modelo & Acurácia (\%) & Acurácia bal. (\%) & Recall$^{*}$ (\%) & F1 macro (\%) \\']
    for s,title in scenarios.items():
        lines.extend([r'\midrule',r'\multicolumn{5}{@{}l}{\textit{'+title+r'}} \\'])
        for m,title_m in names.items():
            if m=='nested':
                if not include_nested: continue
                lines.append(r'\addlinespace[2pt]')
                title_m=r'Seleção interna$^{\dagger}$'
            row=df[(df.base==n)&(df.cenario==s)&(df.modelo==m)].iloc[0]
            lines.append(' & '.join([title_m]+[pct(row[k]) for k in keys])+r' \\')
    note=r'$^{*}$Recall da classe 0 (inoculado). O ensemble usa a média simples das probabilidades dos cinco classificadores.'
    if include_nested:
        note+=r' $^{\dagger}$Em cada rodada e cenário, o LOSO interno escolheu um dos seis candidatos usando apenas os nove vasos de treino.'
    if n==55946:
        note+=r' A análise é exploratória porque erros anteriores orientaram parte das exclusões.'
    lines.extend([r'\bottomrule',r'\end{tabularx}',r'\par\smallskip',r'\parbox{\linewidth}{\footnotesize '+note+'}',r'\end{table}',''])
    suffix='' if include_nested else '_seis_modelos'
    (OUT/f'tabela_{n}{suffix}.tex').write_text('\n'.join(lines),encoding='utf-8')

def workbook():
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(OUT/'resultados.xlsx',engine='openpyxl') as writer:
        for label,stem in [('Desempenho','metricas'),('Efeito das exclusões','impacto'),('Seleção interna','selecao'),('Pesos','pesos'),('Resultados por vaso','por_vaso'),('Controle ambiental','controle_ambiental'),('Inclusão do solo','efeito_solo')]:
            d=pd.read_csv(OUT/f'{stem}.csv')
            if stem=='metricas':
                d=pd.concat([d[d.teste=='todos'],d[d.teste!='todos']])
            for col in ('modelo','selecionado'):
                if col in d: d[col]=d[col].map(names)
            d.to_excel(writer,sheet_name=label,index=False)
            ws=writer.sheets[label]
            ws.freeze_panes='C2'
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            ws.row_dimensions[1].height=28
            for i,col in enumerate(d.columns,1):
                width=max(len(col)+5,15 if d[col].dtype.kind not in ('O','T','U') else int(d[col].astype(str).str.len().max())+4)
                ws.column_dimensions[get_column_letter(i)].width=width
                for j in range(1,len(d)+2):
                    cell=ws.cell(j,i)
                    if j==1:
                        cell.fill=PatternFill('solid',fgColor='12354A')
                        cell.font=Font(color='FFFFFF',bold=True)
                        cell.alignment=Alignment(vertical='center')
                    else:
                        if j%2==0: cell.fill=PatternFill('solid',fgColor='EAF3F6')
                        if d[col].dtype.kind=='f':
                            cell.number_format='0.0000' if col in ['w0','w1','tcn_w0','tcn_w1'] else ('+0.00;-0.00;0.00' if col.endswith('_pp') else '0.00%')

if __name__=='__main__':
    df=calculate()
    for n in SIZES:
        latex(df,n)
        latex(df,n,False)
    old=pd.read_csv(OUT.parent/'nested_mq_tp_ponderado'/'metricas.csv')
    ref=old[(old.cenario=='mq_tp')&(old.teste=='todos')].set_index(['base','modelo'])
    new=df[df.cenario=='mq_solo_tp'].set_index(['base','modelo'])
    diff=[]
    for (n,m),row in new.iterrows():
        for k in keys:
            v=ref.loc[(n,m),k]
            diff.append(dict(base=n,modelo=m,metrica=k,mq_temp_pressao=v,mq_solo_temp_pressao=row[k],delta_pp=100*(row[k]-v)))
    pd.DataFrame(diff).to_csv(OUT/'efeito_solo.csv',index=False)
    workbook()
    print(df[['base','cenario','modelo',*keys]].to_string(index=False))
