"""Compare unchanged old points with new samples in the same coordinate system."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path('../cmd_grid').resolve()))
from plot_coverage import np, plt, NAMES, COLORS, MUTED, representatives, GAP
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

# Chosen visually from the original figure before projecting the additional samples.
REGIONS = {
    '中央偏下': (-.125,.125,-.25,-.125),
    '左侧': (-.3125,-.1875,0,.0625),
    '右侧': (.25,.375,0,.0625),
}
BASE=18000
INK='#132f48'
ACCENT='#126b85'


def inside(p,rect):
    x0,x1,y0,y1=rect
    return (p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)


def occupied(p,rect,n=8):
    x0,x1,y0,y1=rect
    return int(np.count_nonzero(np.histogram2d(*p[inside(p,rect)].T,bins=(n,n//2),
                                               range=((x0,x1),(y0,y1)))[0]))


def report(p,r,proj,action):
    labels=r[:,4].astype(int)
    old=np.arange(len(p))<BASE
    ref=labels==0
    result={}
    for name,rect in REGIONS.items():
        mask=inside(p,rect)
        original=np.bincount(labels[mask&old],minlength=6)
        full=np.bincount(labels[mask],minlength=6)
        # Compare in 12-D: classify new actions by their nearest original observations.
        matches=mask[proj['nearest']]
        knn={}
        for k in (1,5,10):
            hit=matches[:,:k].mean(1)>.5
            knn[k]=np.bincount(labels[BASE:][hit],minlength=6).tolist()
        blocks={}
        for n in (6,8,10):
            blocks[f'{n}x{n//2}']=[occupied(p[ref&old],rect,n),occupied(p[ref],rect,n)]
        result[name]=dict(bounds=rect,original=original.tolist(),expanded=full.tolist(),
                          added=(full-original).tolist(),occupied=blocks,
                          new_by_majority_12d=knn,
                          new_stairs_trajectories=len(np.unique(r[ref&mask&~old][:,[0,1,3]],axis=0)),
                          new_stairs_cmds=len(np.unique(r[ref&mask&~old,5])))
    z=(action-proj['mean'])/proj['sd'].clip(1e-3)
    # Only use non-stair references in the original area. Compare 12-D nearest
    # distances to original and expanded positive stairs and to other surfaces.
    centre=inside(p,REGIONS['中央偏下'])
    result['median_distance_12d']={}
    for j in range(6):
        subset=(labels==j)
        # Exclude each query's own terrain when comparing with that terrain.
        q=z[centre & old & ~ref & ~subset]
        result['median_distance_12d'][NAMES[j]]=[
            float(np.median(cKDTree(z[group]).query(q)[0])) for group in [subset&old,subset]]
    print(json.dumps(result,ensure_ascii=False))
    Path('region_counts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def panel(fig,x,y,s):
    w,h=fig.get_size_inches()
    ax=fig.add_axes([x/w,y/h,s/w,s/h])
    ax.set(xlim=(-.65,.65),ylim=(-.65,.65),aspect='equal',xticks=[],yticks=[])
    return ax


def label(fig,x,y,txt,fs=11,c=INK,bold=False,ha='left'):
    w,h=fig.get_size_inches()
    fig.text(x/w,y/h,txt,fontsize=fs,ha=ha,va='center',color=c,weight='bold' if bold else 'normal')


def save(fig,name):
    fig.savefig(f'{name}.png',dpi=180,facecolor='white')
    plt.close(fig)


def focus(p,labels,stats):
    stairs=labels==0
    old=np.arange(len(p))<BASE
    n=int(stairs.sum())
    fig=plt.figure(figsize=(13.25,6.0))
    label(fig,.29,5.62,'正阶梯    /    增加采样后，原来的空白区域有多少新点？',18,bold=True)
    label(fig,.3,5.19,'固定原始 t-SNE 坐标    ·    仅取地块环带内的单帧 Action    ·    125 组速度指令等量采样',11.5,MUTED)
    for j,(mask,title) in enumerate([(old&stairs,'原样本'),(stairs,'扩充后')]):
        x=.30+4.41*j
        label(fig,x+2.04,4.74,f'{title}    {mask.sum():,} 帧',13,COLORS[0],True,'center')
        ax=panel(fig,x,.43,4.08)
        ax.scatter(*p[mask].T,s=3.2,linewidths=0,color=COLORS[0],alpha=.55)
        for k,(name,(x0,x1,y0,y1)) in enumerate(REGIONS.items()):
            c=ACCENT if k==0 else '#566578'
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=c,
                                   lw=1.5 if k==0 else 1.05,ls='-' if k==0 else '--'))
    label(fig,9.13,4.64,'中央偏下的实线框',13,ACCENT,True)
    s=stats['中央偏下']
    before,after=s['original'][0],s['expanded'][0]
    a,b=s['occupied']['8x4']
    label(fig,9.13,4.11,f'{before}  →  {after} 帧',22,INK,True)
    label(fig,9.13,3.64,f'占正阶梯样本的 {before/3000:.2%}  →  {after/n:.2%}',11,MUTED)
    label(fig,9.13,3.17,f'框内分成 32 格，有点的格子从 {a} 增至 {b}。',10.6,INK)
    label(fig,9.13,2.49,'两侧的虚线框',13,INK,True)
    for j,name in enumerate(['左侧','右侧']):
        s=stats[name]
        label(fig,9.13,2.03-j*.39,f"{name}      {s['original'][0]}  →  {s['expanded'][0]} 帧",12,INK)
    label(fig,9.13,.97,'同一位置、相同点径，均显示全部采样点。',10,MUTED)
    label(fig,9.13,.61,'框选区域根据原图确定，只用于描述这次投影。',10,MUTED)
    save(fig,'stairs')


def six(p,labels,stem='fixed'):
    raw=[np.flatnonzero(labels==j) for j in range(6)]
    thin=[ix[representatives(p[ix])] for ix in raw]
    n=len(raw[0])
    assert len(set(map(len,raw)))==1
    keep=np.zeros(len(labels),bool)
    keep[np.concatenate(thin)]=True
    np.savez_compressed(stem+'_selection.npz',keep=keep,gap=GAP)
    title='固定原 t-SNE 坐标' if stem=='fixed' else '全部样本联合拟合 t-SNE'
    subtitle=f'{title}    ·    排除中央平台和地块边缘    ·    每类地形 125 组速度指令，每组 {n//125} 帧'
    def scatter(ax,j,reduced,size):
        ix=(thin if reduced else raw)[j]
        artist=ax.scatter(*p[ix].T,s=(size*(.71 if reduced else .50))**2,
                          linewidths=0,alpha=.9 if reduced else .38,color=COLORS[j])
        assert np.array_equal(artist.get_offsets(),p[ix])
    fig=plt.figure(figsize=(16.4,7.1))
    label(fig,.26,6.72,'Go2    /    地块环带内的单帧 Action 覆盖范围与使用偏好',19,bold=True)
    label(fig,.27,6.28,subtitle,12,MUTED)
    for j in range(6):
        x=1.56+j*2.45
        label(fig,x+1.165,5.83,NAMES[j],14,COLORS[j],True,'center')
        scatter(panel(fig,x,3.25,2.33),j,True,2.33)
        scatter(panel(fig,x,.72,2.33),j,False,2.33)
    for y,name,note in [(4.43,'覆盖范围','按间距选点'),(1.90,'使用偏好',f'全部 {n:,} 帧')]:
        label(fig,.78,y+.12,name,14,INK,True,'center')
        label(fig,.78,y-.18,note,10.5,MUTED,False,'center')
    label(fig,1.56,.34,'上排从各地形的真实样本中按统一间距选点。下排保留所有样本，同一列中颜色越深，落在该处的样本越多。',11,MUTED)
    save(fig,stem+'_compare')
    for reduced in [True,False]:
        fig=plt.figure(figsize=(13,9.95))
        name='覆盖范围' if reduced else '使用偏好'
        label(fig,.42,9.52,f'Go2    /    单帧 Action 的{name}    ·    每类地形 {n:,} 帧',19,bold=True)
        label(fig,.43,9.05,subtitle+('    ·    按间距选点' if reduced else '    ·    全部样本'),11,MUTED)
        for j in range(6):
            x,y=.39+4.16*(j%3),4.68-4.27*(j//3)
            label(fig,x+1.88,y+3.97,NAMES[j],14,COLORS[j],True,'center')
            scatter(panel(fig,x,y,3.76),j,reduced,3.76)
        save(fig,stem+('_range' if reduced else '_preference'))


if __name__=='__main__':
    sample=np.load('expanded.npz')
    r=sample['records']
    labels=r[:,4].astype(int)
    proj=np.load('fixed_tsne.npz')
    xy=proj['xy'].astype(float)
    anchor=xy[:BASE]
    assert np.array_equal(anchor,np.load('../cmd_grid/ring_tsne.npz')['xy'])
    p=(xy-(anchor.min(0)+anchor.max(0))*.5)/(1.06*np.ptp(anchor,axis=0).max())
    print('limits',p.min(0),p.max(0))
    assert abs(p).max()<=.65
    stats=report(p,r,proj,sample['action'])
    focus(p,labels,stats)
    six(p,labels)
