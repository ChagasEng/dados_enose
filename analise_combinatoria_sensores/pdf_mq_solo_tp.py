"""Produz o PDF de leitura a partir dos CSVs verificados."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
OUT=Path(__file__).resolve().parent/'nested_mq_solo_tp_ponderado'
ink,teal,muted,light='#12354a','#006b65','#445d69','#e8f4f1'
names={'et':'Extra Trees','rf':'Random Forest','tcn':'TCN','mlp':'MLP (ANN)','knn':'k-NN','ensemble':'Ensemble','nested':'Seleção interna'}
fields=['acuracia','acuracia_balanceada','recall_classe_0','f1_macro']
def page(i,title,sub):
    global fig
    fig=plt.figure(figsize=(8.27,11.69))
    label(.08,.94,'NARIZ ELETRÔNICO     /     VALIDAÇÃO POR VASO',9,teal,True)
    label(.92,.94,f'{i:02}   /   04',9,muted,False,'right')
    label(.08,.886,title,21,ink,True)
    label(.08,.845,sub,10,muted)
    box(.815,.002,teal)
    box(.071,.001,muted)
    label(.08,.047,'MQ-2, MQ-3, MQ-8, MQ-135 e MQ-138     •     Solo binário no segundo cenário (1 seco, 0 úmido)',9,muted)
def label(x,y,t,size=10,c=ink,b=False,a='left'):
    fig.text(x,y,t,fontsize=size,color=c,weight='bold' if b else 'normal',va='center',ha=a)
def box(y,h,c):
    fig.add_artist(Rectangle((.08,y),.84,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
def number(v,delta):
    return (f'{v:+.2f}' if delta else f'{v*100:.2f}').replace('.',',')
def draw(df,delta,soil=False):
    cols=[.094,.46,.615,.761,.903]
    for x,t in zip(cols,['Modelo','Acurácia','Acurácia bal.','Recall (0)','F1 macro']):
        label(x,.79,t,9,muted,True,'left' if x<.1 else 'right')
    for i,s in enumerate([55946,63492] if soil else ['mq','mq_solo_tp']):
        y=.751-i*.302
        box(y-.016,.032,ink)
        label(.094,y,['Base filtrada   /   55.946 leituras','Base completa   /   63.492 leituras'][i] if soil else ['Cinco sensores MQ','Cinco sensores MQ + solo binário, temperatura e pressão'][i],10,'white',True)
        for j,(m,name) in enumerate(names.items()):
            pos=y-.037-j*.033
            row=df[((df.base if soil else df.cenario)==s)&(df.modelo==m)]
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
    impact=pd.read_csv(OUT/'impacto.csv')
    with PdfPages(OUT/'comparacao_loso.pdf') as pdf:
        for i,(n,title,sub) in enumerate([(55946,'Base filtrada   /   55.946 leituras','31 coletas   •   26.342 inoculadas e 29.604 controles   •   Métricas em %'),
                                          (63492,'Base completa   /   63.492 leituras','36 coletas   •   29.044 inoculadas e 34.448 controles   •   Métricas em %')],1):
            page(i,title,sub)
            draw(df[(df.base==n)&(df.teste=='todos')],False)
            notes('Como ler a tabela',[
                'O recall mede a identificação dos inoculados. Os pesos de classe foram calculados no treino.',
                'O ensemble usa a média simples das probabilidades dos cinco classificadores.',
                'Em cada cenário, o LOSO interno escolheu um dos seis candidatos sem usar o vaso de teste.',
                'Parte das exclusões foi motivada por erros anteriores. A análise filtrada é exploratória.' if i==1
                else 'A base completa inclui as cinco coletas retiradas na análise filtrada. Os dez vasos são os mesmos.'])
        page(3,'Influência das cinco exclusões','Base filtrada menos base completa   •   Diferenças em pontos percentuais')
        draw(impact,True)
        notes('Interpretação',[
            'Valores positivos indicam desempenho maior na base filtrada. O recall refere-se aos inoculados.',
            'O contraste reúne a mudança das leituras avaliadas e a mudança dos dados de treinamento.',
            'A planilha separa os dois efeitos ao comparar também as 55.946 leituras em comum.',
            'As diferenças foram calculadas antes do arredondamento. Os dez vasos são as unidades biológicas.'])

        page(4,'Inclusão da condição do solo','Cinco MQ, temperatura e pressão com e sem solo binário   •   Variação em pontos percentuais')
        draw(pd.read_csv(OUT/'efeito_solo.csv'),True,True)
        ctrl=pd.read_csv(OUT/'controle_ambiental.csv').set_index('n')
        notes('Controle com solo, temperatura e pressão, sem os sensores MQ',[
            'O Extra Trees classificou corretamente '+number(ctrl.loc[55946,'acuracia'],False)+'% das leituras na base filtrada e',
            number(ctrl.loc[63492,'acuracia'],False)+'% na base completa. As variáveis ambientais também contêm informação sobre os grupos.',
            'Na tabela acima, valores positivos indicam aumento da métrica após incluir o solo binário.',
            'A contribuição preditiva dessas variáveis não comprova compensação ambiental dos sinais MQ.'])
