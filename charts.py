"""Rebuild figures from the two published aggregate files or your own run."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

INK, BLUE, GREEN, RUST = '#173450', '#155b9b', '#037968', '#b84927'
keys = ['rbt3','tfidf_logistic_regression','tfidf_naive_bayes']
names = ['RBT3','逻辑回归','朴素贝叶斯']
colors = [GREEN, BLUE, RUST]


def render(ref, extra, dest):
    dest.mkdir(parents=True,exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei','SimSun'] if f in fonts),None)
    if not font:
        raise RuntimeError("Install a Chinese font, for example Noto Sans CJK SC")
    plt.rcParams.update({'font.family':font,'font.size':12,'text.color':INK,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#a5b8c5',
                         'ytick.color':INK,'xtick.color':INK,'axes.unicode_minus':False})
    def save(fig, name):
        fig.savefig(dest/(name+'.png'),dpi=220,facecolor='white',bbox_inches='tight',pad_inches=.12)
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.2,3.15))
    metrics = ['accuracy','macro_f1','negative_recall']
    for j,key in enumerate(keys):
        xx=np.array([ref['grouped_test'][key][field]*100 for field in metrics])
        yy=np.array([8,4,0])-j
        ax.hlines(yy,80,xx,color=colors[j],lw=2)
        ax.scatter(xx,yy,color=colors[j],s=62,label=names[j])
        for x,y in zip(xx,yy):
            ax.text(x+.23,y,f'{x:.2f}',va='center',color=colors[j],weight='bold',fontsize=11)
    ax.set(yticks=[7,3,-1],yticklabels=['准确率','宏平均 F1','负面召回率'],xlim=(80,89),ylim=(-2.7,9))
    ax.tick_params(length=0,pad=7)
    ax.set_xticks(range(80,89,2),[f'{i}%' for i in range(80,89,2)])
    ax.grid(axis='x',color='#e4ebef');ax.set_axisbelow(True)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save(fig,'methods')

    matrix=ref['grouped_test']['rbt3']['confusion_matrix']
    fig,ax=plt.subplots(figsize=(5.4,2.65))
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            ratio=v/sum(row)
            color=GREEN if i==j else RUST
            ax.add_patch(plt.Rectangle((j,i),1,1,facecolor=color,alpha=.10+.82*ratio,edgecolor='white',lw=3))
            ax.text(j+.5,i+.5,f'{v} 条  ({ratio:.1%})',ha='center',va='center',
                    weight='bold',color='white' if ratio>.6 else color)
    ax.set(xlim=(0,2),ylim=(2,0),xticks=[.5,1.5],xticklabels=['预测负面','预测正面'],
           yticks=[.5,1.5],yticklabels=['原标签负面','原标签正面'])
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(length=0,pad=6);ax.xaxis.tick_top()
    save(fig,'errors')

    fig,ax=plt.subplots(figsize=(8.2,2.95))
    xx=[64,128,256]
    series=extra['lengths']
    for i,(g,name,color) in enumerate([('short','原长度 ≤128',BLUE),('long','原长度 >128',GREEN)]):
        yy=[extra['by_length']['rbt'+str(l)][g]['accuracy']*100 for l in xx]
        ax.plot(xx,yy,marker='o',label=name,lw=2,color=color)
        for x,y in zip(xx,yy):
            ax.annotate(f'{y:.2f}%',(x,y),xytext=(0,-17 if (i==0 or x==64) else 9),
                        textcoords='offset points',ha='center',fontsize=11,color=color,weight='bold')
    ax.set(xlim=(44,276),ylim=(74,94),xticks=xx,xticklabels=[f'{n} 词元' for n in xx])
    ax.set_yticks([75,80,85,90],[f'{x}%' for x in [75,80,85,90]])
    ax.grid(axis='y',color='#e4ebef')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    save(fig,'lengths')

    fig,ax=plt.subplots(figsize=(8.2,3.05))
    for i,k in enumerate(['rbt128',*keys[1:]]):
        vals=[extra['top_k'][k][str(x)]['hits'] for x in (100,500,1000)]
        bars=ax.bar(np.arange(3)+(i-1)*.25,vals,width=.21,label=names[i],color=colors[i])
        ax.bar_label(bars,padding=3,fontsize=11,weight='bold')
    ax.set(ylim=(0,985),xticks=range(3),xticklabels=['先看 100 条','先看 500 条','先看 1,000 条'])
    ax.set_yticks([0,300,600,900],['0','300','600','900 条'])
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e4ebef')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    save(fig,'budget')

    fig,ax=plt.subplots(figsize=(8.2,2.45))
    ts=ref['validation_thresholds']
    for j,(field,color,label) in enumerate([('recall',RUST,'负面召回率'),('precision',GREEN,'负面精确率')]):
        yy=[]
        for t in ts.values():
            (a,b),(c,d)=t['confusion_matrix']
            yy.append(100*a/(a+(b if not j else c)))
        ax.plot(list(ts),yy,marker='o',color=color,lw=2,label=label)
        for i,y in enumerate(yy):
            ax.annotate(f'{y:.2f}%',(i,y),xytext=(0,7 if j else -17),ha='center',
                        textcoords='offset points',color=color,weight='bold',fontsize=11)
    ax.set(ylim=(73,92),xlim=(-.17,2.17))
    ax.set_yticks([75,80,85,90],[f'{x}%' for x in [75,80,85,90]])
    ax.grid(axis='y',color='#e4ebef');ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    save(fig,'thresholds')

    fig,ax=plt.subplots(figsize=(8.2,2.65))
    ax.plot(*zip(*ref['training_loss']),color=BLUE,lw=1.8,label='训练损失（每 20 步）')
    ax.plot([v['step'] for v in ref['validation']],[v['eval_loss'] for v in ref['validation']],
            color=RUST,ls='--',marker='o',lw=2,label='验证损失（每轮）')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
    ax.set(xlim=(0,1600),ylim=(.15,.75),xticks=[0,509,1018,1527])
    ax.grid(axis='y',color='#e4ebef')
    save(fig,'loss')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true',help='Read new output files instead of the published JSON')
    args=parser.parse_args()
    root=Path('output') if args.local else Path('.')
    get=lambda name:json.loads((root/name).read_text(encoding='utf8'))
    render(get('comparison.json' if args.local else 'results.json'),get('study.json'),Path('output/charts'))
