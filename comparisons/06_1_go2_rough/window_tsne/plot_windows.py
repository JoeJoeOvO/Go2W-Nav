"""Linked sample IDs within each window duration, common colors across all durations."""
from cohort import np, NAMES, COLORS, TIMES, Path
from plot_maps import plt, mpl, legend
import json

import sys
whole='--ring' in sys.argv
data=np.load('ring_embedding.npz' if whole else 'embedding.npz')
labels=data['index'][:,3]
order=np.random.default_rng(123).permutation(len(labels))
color=np.array(COLORS)[labels]
main=json.load(open('metrics.json'))['two_seconds']
mix=np.array(main['main']['mean'])[:,2].mean(-1)
ticks=['单帧']+[f'{ms} ms' if ms<1000 else f'{ms/1000:g} s' for ms in TIMES[1:]]
dim=[12*(1+ms//20) for ms in TIMES]
plt.rcParams.update({'axes.titleweight':'normal'})

def panel(ax,i,j=None,size=4):
    xy=data['xy'][i]
    center=(xy.max(0)+xy.min(0))/2
    xy=xy-center
    limit=np.abs(xy).max()*1.05
    if j is not None and i!=0:
        ax.scatter(*xy.T,s=size*.75,c='#d8e0e9',alpha=.65,lw=0)
    mask=order if j is None else np.flatnonzero(labels==j)
    ax.scatter(*xy[mask].T,s=size,c=color[mask],alpha=.78,lw=0)
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal',xticks=[],yticks=[])
    for sp in ax.spines.values():
        sp.set_color('#e0e6ec')

def overview(ids,file):
    n=len(ids)//2
    fig,axes=plt.subplots(2,n,figsize=(4.05*n,10.0))
    fig.subplots_adjust(top=.80,bottom=.077,left=.026,right=.974,hspace=.30,wspace=.07)
    fig.text(.033,.937,'Go2    /    从单帧动作到连续两秒的动作序列',fontsize=20,weight='bold')
    fig.text(.033,.895,('全程在环带内的 929 个起点' if whole else '同一批 2,151 个起点')+'    ·    每 20 毫秒拼接一次 12 维输出    ·    每幅图独立拟合 t-SNE',fontsize=12,color='#465d73')
    fig.legend(handles=legend,ncol=6,loc='upper left',bbox_to_anchor=(.016,.888),frameon=False,handletextpad=.15,columnspacing=1.65)
    for ax,i in zip(axes.flat,ids):
        panel(ax,i,size=4.8)
        ax.set_title(f'{ticks[i]}   /   {dim[i]} 维',pad=7,fontsize=13,weight='bold')
    fig.text(.034,.027,'各图颜色含义相同。不同时间窗的坐标不能直接对齐，重叠程度在原始向量空间中计算。',fontsize=11,color='#465d73')
    fig.savefig(file,dpi=155)
    plt.close(fig)

if __name__=='__main__':
    if whole:
        overview([0,2,3,4,7,9],'ring_overview.png')
        overview(range(10),'ring_all.png')
        sys.exit(0)
    if '--single' not in sys.argv:
        overview([0,2,3,4,7,9],'overview.png')
        overview(range(10),'all_windows.png')
    Path('panels').mkdir(exist_ok=True)
    for i,ms in enumerate(TIMES):
        if '--single' in sys.argv and i!=0:
            continue
        fig=plt.figure(figsize=(13.5,7.4))
        fig.text(.032,.925,f'Go2   /   {ticks[i]}     ·     {ms//20+1} 帧     ·     {dim[i]} 维',weight='bold',fontsize=19)
        fig.text(.032,.861,'左图为六类合图，右图在同一坐标下分别展示各地形。'+('灰点表示其余地形。' if i else ''),color='#50667d',fontsize=12)
        ax=fig.add_axes([.027,.105,.39,.713])
        panel(ax,i,size=9.3)
        for j in range(6):
            ax=fig.add_axes([.441+.184*(j%3),.484-.377*(j//3),.172,.31])
            panel(ax,i,j,size=3.9)
            ax.set_title(f'{NAMES[j]}   ·   {sum(labels==j)} 段',fontsize=11,color=COLORS[j],weight='bold')
        fig.legend(handles=legend,ncol=6,loc='lower left',bbox_to_anchor=(.012,.008),frameon=False,handletextpad=.05,columnspacing=.8,fontsize=10)
        fig.text(.45,.036,f'原始 {dim[i]} 维空间跨地图检索    ·    20 个近邻中其他地形占 {mix[i]:.2%}',fontsize=11,color='#405772')
        fig.savefig(f'panels/{ms:04d}ms.png',dpi=135)
        plt.close(fig)
