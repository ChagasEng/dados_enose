from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
out=Path(__file__).resolve().parent/'abstencao_et'
d=pd.read_csv(out/'limiares.csv')
fig,axes=plt.subplots(2,1,figsize=(10,8.5),sharex=True,sharey=True)
right_axes=[]
fig.subplots_adjust(top=.81,bottom=.14,hspace=.48,left=.1,right=.89)
fig.text(.1,.935,'Onde a queda dos erros desacelera?',fontsize=20,weight='bold',color='#183346')
fig.text(.1,.89,'Extra Trees com cinco MQ e temperatura   |   LOSO por vaso   |   Pesos por classe no treino',fontsize=11,color='#42586c')
for ax,(soil,a) in zip(axes,d[(d.cenario=='mq_temp') & (d.limiar<=85)].groupby('solo')):
 x,y=a[['limiar','erros']].values.T
 def fit(i,j):
    z=np.column_stack([np.ones(len(x)),x,np.maximum(x-i,0),np.maximum(x-j,0)])
    b=np.linalg.lstsq(z,y,rcond=None)[0]
    return np.sum((y-z@b)**2),i,j,np.cumsum(b[1:])
 _,i,j,b=min(fit(i,j) for i in range(52,81) for j in range(i+3,84))
 print(soil,i,j,b)
 ax.set_title('Solo '+soil,loc='left',pad=22,fontweight='bold',color='#183346')
 ax.plot(x,y,'o-',clip_on=False,ms=4,color='#145476',lw=2)
 ax.set(xlim=(50,85),ylim=(0,2500),yticks=range(0,2501,500),xticks=range(50,86,5))
 ax.tick_params(axis='x',labelbottom=True)
 ax.grid(axis='y',alpha=.2)
 ax.set_ylabel('Erros',color='#145476')
 r=ax.twinx()
 right_axes.append(r)
 r.plot(x,a.cobertura*100,'--',lw=1.8,color='#b75710')
 r.set(ylim=(0,100),yticks=range(0,101,20))
 r.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
 r.set_ylabel('Cobertura',color='#b75710')
 for k in [i,j]:
    ax.axvline(k,color='#647784',lw=.9,ls=':')
    ax.text(k,1.025,str(k)+'%',transform=ax.get_xaxis_transform(),ha='center',va='bottom',color='#183346',weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
 for sp in [ax,r]:
    sp.spines['top'].set_visible(False)
 ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
 if soil=='seco':
    ax.axvspan(60,76,color='#21906A',alpha=.09)
    ax.text(68,590,'309 a 307 erros',ha='center',color='#12644d',weight='bold')
 else:
    ax.text(76,280,'Zero erros a partir de 71%',ha='center',color='#145476')
axes[1].set_xlabel('Limiar de confiança')
fig.text(.1,.035,'As linhas verticais indicam as duas mudanças de inclinação estimadas por regressão segmentada de 50% a 85%.',fontsize=9)
fig.legend([axes[0].lines[0],right_axes[0].lines[0]],['Erros (eixo esquerdo)','Cobertura (eixo direito)'],loc='upper right',bbox_to_anchor=(.91,.879),ncol=2,frameon=False)
for pair in (axes,right_axes):
 for attr in ('get_xlim','get_ylim','get_xticks','get_yticks'):
    np.testing.assert_array_equal(getattr(pair[0],attr)(),getattr(pair[1],attr)())
for ext in ['pdf','png']:fig.savefig(out/('inflexao_et.'+ext),dpi=180)

