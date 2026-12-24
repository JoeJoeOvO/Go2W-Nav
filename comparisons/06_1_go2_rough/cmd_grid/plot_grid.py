"""Controlled CMD plots. Use common size and alpha so density remains visible."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('../action_order').resolve()))
from plot_maps import np, mpl, plt, NAMES, SLUGS, COLORS, legend
from sklearn.manifold import TSNE
import sklearn

def embed(name):
    x=np.load(f'{name}_samples.npz')['action']
    z=(x-x.mean(0))/x.std(0).clip(1e-3)
    fit=TSNE(n_components=2,perplexity=50,init='pca',learning_rate='auto',random_state=123,
             max_iter=1000,n_jobs=5)
    xy=fit.fit_transform(z)
    assert xy.shape==(18000,2) and np.isfinite(xy).all()
    np.savez_compressed(name+'_tsne.npz',xy=xy,kl=fit.kl_divergence_,iters=fit.n_iter_+1,
                        sklearn=sklearn.__version__,mean=x.mean(0),sd=x.std(0))
    print('fitted',name,fit.kl_divergence_,flush=True)

def plot(name):
    root=Path(name)
    root.mkdir(exist_ok=True)
    xy=np.load(name+'_tsne.npz')['xy']
    labels=np.load(name+'_samples.npz')['records'][:,4].astype(int)
    assert np.array_equal(np.bincount(labels),np.full(6,3000))
    colors=np.asarray(COLORS)[labels]
    center=(xy.max(0)+xy.min(0))*.5
    radius=np.ptp(xy,axis=0).max()*.53
    order=np.random.default_rng(123).permutation(len(xy))
    subtitle='从地块中心起步，持续执行目标指令' if name=='direct' else '先进入地块环带，再切换到目标指令'
    def panel(ax,j=None,size=1.95,axes=False):
        ix=order if j is None else np.flatnonzero(labels==j)
        title='六类合并' if j is None else NAMES[j]
        col='#1c3049' if j is None else COLORS[j]
        artist=ax.scatter(*xy[ix].T,s=size,c=colors[ix],alpha=.72,linewidths=0)
        assert len(ax.collections)==1 and np.array_equal(artist.get_offsets(),xy[ix])
        ax.set(xlim=center[0]+np.array([-1,1])*radius,ylim=center[1]+np.array([-1,1])*radius,aspect='equal')
        if not axes:
            ax.set_xticks([]); ax.set_yticks([])
        else:
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
        ax.set_title(f'{title}    {len(ix):,} 帧',fontsize=15 if axes else 12,pad=7,color=col)
    def header(fig):
        fig.text(.04,.927,'Go2    /    相同速度指令下的单帧 Action 分布',fontsize=20,weight='bold')
        fig.text(.04,.874,subtitle+'    ·    每类 125 组指令，每组 24 帧    ·    六类共用 t-SNE 坐标',fontsize=12,color='#49627b')
    fig,axs=plt.subplots(2,3,figsize=(13,9.8))
    fig.subplots_adjust(top=.818,bottom=.04,left=.03,right=.97,wspace=.04,hspace=.20)
    header(fig)
    for j,ax in enumerate(axs.flat):panel(ax,j)
    fig.savefig(root/'six.png',dpi=175)
    plt.close(fig)
    fig=plt.figure(figsize=(14,7.6))
    header(fig)
    panel(fig.add_axes([.028,.11,.387,.705]),size=1.3)
    for j in range(6):
        panel(fig.add_axes([.445+(j%3)*.184,.485-(j//3)*.38,.169,.308]),j,.92)
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.008),ncol=6,frameon=False)
    fig.savefig(root/'panel.png',dpi=175)
    plt.close(fig)
    for j in [None,*range(6)]:
        fig=plt.figure(figsize=(8,8.8))
        panel(fig.add_axes([.105,.135,.84,.764]),j,3.0 if j is None else 5.5,True)
        if j is None:
            fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.023),ncol=6,
                       handletextpad=.15,columnspacing=.75,frameon=False,fontsize=10)
        else:
            fig.text(.5,.04,subtitle+'    ·    125 组指令，每组 24 帧',ha='center',color='#51677c')
        fig.savefig(root/('all.png' if j is None else SLUGS[j]+'.png'),dpi=180)
        plt.close(fig)

if __name__=='__main__':
    for key in sys.argv[1:]:
        if not Path(key+'_tsne.npz').exists(): embed(key)
        plot(key)
