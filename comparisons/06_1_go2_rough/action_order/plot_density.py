"""Redistribute visual emphasis, keeping all balanced3000 IDs and their joint embedding."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from plot_maps import plt, mpl, legend, NAMES, SLUGS, COLORS

out=Path('balanced3000_adaptive')
out.mkdir(exist_ok=True)
with np.load('balanced3000.npz') as f:
    xy=f['xy']
    ids=f['index']
labels=ids[:,3]
assert np.unique(ids[:,:3],axis=0).shape[0]==18000
assert (np.bincount(labels)==3000).all()
limit=np.abs(xy).max()*1.04
palette=mpl.colors.to_rgba_array(COLORS)
def panel(ax,j=None,scale=1,standalone=False):
    mixed=j is None
    index=np.random.default_rng(42).permutation(len(xy)) if mixed else np.flatnonzero(labels==j)
    a=xy[index]
    distances=cKDTree(a).query(a,9)[0]
    # Use the same reference radius for all six individual plots.
    relative=distances[:,8]/(1.52 if mixed else 3.3)
    area=np.clip(relative**1.24,.22,1.28)
    alpha=np.clip(.80*relative**.58,.24,.86)
    rgba=palette[labels[index]].copy()
    rgba[:,3]=alpha
    artist=ax.scatter(*a.T,s=area*scale,c=rgba,linewidths=0)
    assert np.array_equal(artist.get_offsets(),a) and len(ax.collections)==1
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal')
    if standalone:
        ax.tick_params(length=0,labelsize=8)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    title='六类合并' if mixed else NAMES[j]
    ax.set_title(f'{title}    {len(a):,} 帧',pad=8,fontsize=16 if standalone else 12,
                 color='#162e47' if mixed else COLORS[j])

def header(fig):
    fig.text(.042,.932,'Go2    /    六类地形的单帧 Action 分布',fontsize=20,weight='bold')
    fig.text(.042,.882,'每类 3,000 帧，共用 t-SNE 坐标。密集处的点更小、更透明，所有样本均保留。',fontsize=11.8,color='#476078')

fig,axes=plt.subplots(2,3,figsize=(13,9.8))
fig.subplots_adjust(top=.83,bottom=.035,left=.03,right=.97,wspace=.055,hspace=.19)
header(fig)
for j,ax in enumerate(axes.flat):
    panel(ax,j,2.65)
fig.savefig(out/'six.png',dpi=180)
plt.close(fig)
fig=plt.figure(figsize=(14,7.6))
header(fig)
panel(fig.add_axes([.03,.115,.384,.707]),scale=1.36)
for j in range(6):
    panel(fig.add_axes([.445+(j%3)*.184,.496-(j//3)*.38,.169,.311]),j,.97)
fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.012),frameon=False,ncol=6,fontsize=11)
fig.savefig(out/'panel.png',dpi=190)
plt.close(fig)
for j in [None,*range(6)]:
    fig=plt.figure(figsize=(8,8.8))
    ax=fig.add_axes([.105,.135,.84,.764])
    panel(ax,j,2.6 if j is None else 6.9,True)
    if j is None:
        fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.025),ncol=6,
                   handletextpad=.15,columnspacing=.75,frameon=False,fontsize=10)
    else:
        fig.text(.5,.049,f'Go2  ·  {SLUGS[j]}  ·  按局部密度调整点的大小和透明度',ha='center',color='#51677c')
    fig.savefig(out/('all.png' if j is None else SLUGS[j]+'.png'),dpi=205)
    plt.close(fig)
