"""One shared projection per dataset. Each standalone panel preserves its limits."""
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
from samples import NAMES, SLUGS, COLORS
from pathlib import Path
import matplotlib.ft2font as ft

mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                     'font.size':11, 'text.color':'#162e47', 'axes.labelcolor':'#405572',
                     'axes.titleweight':'bold', 'axes.edgecolor':'#e1e6ed',
                     'xtick.color':'#718395','ytick.color':'#718395'})
legend=[Line2D([],[],color=c,marker='o',markersize=7,linestyle='none',label=n)
        for c,n in zip(COLORS,NAMES)]

def render(key):
    with np.load(key+'.npz') as a:
        xy=a['xy']
        lab=a['index'][:,3]
    full=key=='full'
    text={'full':'全量采样','balanced':'六类均衡采样','balanced3000':'每类均衡抽取 3,000 帧','band':'运动指令下的地块环带'}[key]
    large=abs(xy).max()*1.04
    order=np.random.default_rng(42).permutation(len(xy))
    col=np.asarray(COLORS)[lab]
    def panel(ax, i, single=False):
        mask=order if i is None else np.flatnonzero(lab==i)
        s=(1.2 if full else 9.2) if single else ((.42 if full else 3.9) if i is None else (.21 if full else 1.7))
        if key=="balanced3000":
            s=5.0 if single else (1.65 if i is None else .96)
        ax.scatter(*xy[mask].T,s=s,c=col[mask],alpha=(.52 if full else .76) if i is None else .78,linewidths=0)
        ax.set(xlim=(-large,large),ylim=(-large,large),aspect='equal')
        ax.tick_params(length=0,labelsize=8)
        if single:
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
        else:
            ax.set_xticks([]); ax.set_yticks([])
        if i is None:
            title=f'六类合并    {len(mask):,} 帧'
        else:
            title=f'{NAMES[i]}    {len(mask):,} 帧'
        ax.set_title(title,fontsize=16 if single else (13 if i is None else 11),
                     color=COLORS[i] if i is not None else '#192f44',pad=7)
    fig=plt.figure(figsize=(14,7.6))
    fig.text(.035,.935,'Go2    /    六类 Rough 地形的单帧 Action 分布',fontsize=20,weight='bold')
    sub=f'{text}    ·    12 维策略输出    ·    共同拟合一次 t-SNE    ·    三张随机地图'
    fig.text(.035,.875,sub,fontsize=12,color='#476078')
    panel(fig.add_axes([.03,.119,.384,.707]),None)
    for j in range(6):
        panel(fig.add_axes([.445+(j%3)*.184,.496-(j//3)*.38,.169,.311]),j)
    fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.02,.008),frameon=False,
               handletextpad=.1,ncol=6,fontsize=10,columnspacing=.95)
    fig.text(.472,.038,'各图共用 t-SNE 坐标，每张分图仅显示对应地形的动作。',fontsize=10,color='#476078')
    fig.savefig(f'{key}_panel.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,9.8))
    fig.subplots_adjust(top=.842,bottom=.044,left=.033,right=.967,wspace=.055,hspace=.18)
    fig.text(.043,.929,'Go2    /    六类地形的单帧 Action 分布',fontsize=20,weight='bold')
    fig.text(.043,.882,f'{text}    ·    {len(lab):,} 帧    ·    六类共同拟合 t-SNE，各图坐标范围一致',fontsize=12,color='#476078')
    for j,ax in enumerate(axes.flat):
        panel(ax,j)
        ax.collections[0].set_sizes([.72 if full else (3.15 if key=="balanced3000" else 7.0)])
        ax.title.set_fontsize(13)
        assert len(ax.collections)==1 and len(ax.collections[0].get_offsets())==sum(lab==j)
    fig.savefig(f'{key}_six.png',dpi=155)
    plt.close(fig)
    if key=='band':
        return
    root=Path(key)
    root.mkdir(exist_ok=True)
    for j in [None,*range(6)]:
        fig=plt.figure(figsize=(8,8.8))
        ax=fig.add_axes([.105,.135,.84,.764])
        panel(ax,j,True)
        if j is None:
            fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.025),ncol=6,
                       handletextpad=.15,columnspacing=.75,frameon=False,fontsize=10)
        else:
            fig.text(.5,.049,f'Go2  ·  {text}  ·  {SLUGS[j]}',ha='center',color='#51677c')
        fig.savefig(root/('all.png' if j is None else SLUGS[j]+'.png'),dpi=180)
        plt.close(fig)

if __name__=='__main__':
    for name in sys.argv[1:]:
        render(name)
