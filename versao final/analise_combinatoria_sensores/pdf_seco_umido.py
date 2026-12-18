"""Produz o PDF de leitura a partir dos CSVs verificados."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
OUT=Path(__file__).resolve().parent/'loso_seco_umido_ponderado'
ink,teal,muted,light='#12354a','#006b65','#445d69','#e8f4f1'
names={'et':'Extra Trees','rf':'Random Forest','tcn':'TCN','mlp':'MLP (ANN)','knn':'k-NN','ensemble':'Ensemble','nested':'Seleção interna'}
fields=['acuracia','acuracia_balanceada','recall_classe_0','f1_macro']
def page(i,title,sub):
    global fig
    fig=plt.figure(figsize=(8.27,11.69))
    label(.08,.94,'NARIZ ELETRÔNICO     /     VALIDAÇÃO POR VASO',9,teal,True)
    label(.92,.94,f'{i:02}   /   03',9,muted,False,'right')
    label(.08,.886,title,21,ink,True)
    label(.08,.845,sub,10,muted)
    box(.815,.002,teal)
    box(.071,.001,muted)
    label(.08,.047,'MQ-2, MQ-3, MQ-8, MQ-135 e MQ-138     •     Sem pressão, MQ-7 ou PCA',9,muted)
def label(x,y,t,size=10,c=ink,b=False,a='left'):
    fig.text(x,y,t,fontsize=size,color=c,weight='bold' if b else 'normal',va='center',ha=a)
def box(y,h,c):
    fig.add_artist(Rectangle((.08,y),.84,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
def number(v,delta):
    return (f'{v:+.2f}' if delta else f'{v*100:.2f}').replace('.',',')
def draw(df,delta):
    cols=[.094,.46,.615,.761,.903]
    for x,t in zip(cols,['Modelo','Acurácia','Acurácia bal.','Recall (0)','F1 macro']):
        label(x,.79,t,9,muted,True,'left' if x<.1 else 'right')
    for i,s in enumerate(['mq','mq_temp']):
        y=.751-i*.302
        box(y-.016,.032,ink)
        label(.094,y,['Cinco sensores MQ','Cinco sensores MQ + temperatura'][i],10,'white',True)
        for j,(m,name) in enumerate(names.items()):
            pos=y-.037-j*.033
            row=df[(df.cenario==s)&(df.modelo==m)]
            special=m=='nested'
            if j%2==0: box(pos-.016,.032,light if special else '#f4f7f8')
            label(.094,pos,name,10,teal if special else ink,special)
            for x,k in zip(cols[1:],fields):
                v=row[row.metrica==k].delta_pp.item() if delta else row[k].item()
                label(x,pos,number(v,delta),10,teal if special else ink,special,'right')
def notes(title,lines):
    label(.08,.175,title,10,teal,True)
    for j,l in enumerate(lines): label(.08,.15-j*.019,l,9,muted)
    pdf.savefig(fig)
    plt.close(fig)
if __name__=='__main__':
    df=pd.read_csv(OUT/'metricas.csv')
    sens=pd.read_csv(OUT/'sensibilidade_et.csv')
    with PdfPages(OUT/'comparacao_loso.pdf') as pdf:
        for i,(n,title,sub) in enumerate([(33775,'Solo seco   /   33.775 leituras','16 coletas   •   15.138 inoculadas e 18.637 controles   •   Métricas em %'),
                                          (22171,'Solo úmido   /   22.171 leituras','15 coletas   •   11.204 inoculadas e 10.967 controles   •   Métricas em %')],1):
            page(i,title,sub)
            draw(df[(df.base==n)&(df.teste=='todos')],False)
            notes('Como ler a tabela',[
                'O recall mede a identificação dos inoculados. Os pesos de classe foram calculados no treino.',
                'O ensemble usa a média simples das probabilidades dos cinco classificadores.',
                'Em cada cenário, o LOSO interno escolheu um dos seis candidatos sem usar o vaso de teste.',
                'Os dez vasos aparecem nas duas condições. Os modelos foram treinados separadamente.'])
        page(3,'O que muda entre as condições','Acurácia balanceada por leitura (%)   •   Extra Trees   •   LOSO por vaso')
        for x,h in [(.094,'Conjunto avaliado'),(.72,'Seco'),(.9,'Úmido')]:
            label(x,.78,h,10,muted,True,'left' if x<.1 else 'right')
        for i,(s,name) in enumerate([('mq','Cinco MQ'),('mq_temp','Cinco MQ + temperatura'),('temp','Apenas temperatura')]):
            y=.73-i*.175
            box(y-.016,.032,ink)
            label(.094,y,name,10,'white',True)
            for j,(key,desc) in enumerate([('filtrada','31 coletas, mediana por coleta'),('por_leitura','31 coletas, corte por leitura'),('completa','36 coletas, mediana por coleta')]):
                if s=='temp' and j: continue
                pos=y-.042-j*.039
                label(.094,pos,desc)
                for x,n,solo in [(.72,33775,'seco'),(.9,22171,'umido')]:
                    if key=='filtrada' and s!='temp':
                        row=df[(df.base==n)&(df.modelo=='et')&(df.cenario==s)]
                    else:
                        row=sens[(sens.solo==solo)&(sens.criterio==key)&(sens.cenario==s)]
                    label(x,pos,number(row.acuracia_balanceada.item(),False),10,ink,True,'right')
        label(.08,.27,'O corte por leitura muda cinco registros em duas coletas do dia 13.',10,muted)
        label(.08,.24,'O controle com temperatura isolada mede a informação disponível sem os sensores MQ.',10,muted)
        notes('Limites da interpretação',[
            'Solo seco e úmido são faixas do sensor de solo. A base não contém umidade relativa do ar.',
            'As coletas secas ocorreram nos dias 11 a 13 e as úmidas nos dias 18 e 19.',
            'As diferenças podem refletir o dia de coleta e outras mudanças além da condição do solo.',
            'Erros anteriores orientaram parte das exclusões. A análise de 31 coletas é exploratória.'])
