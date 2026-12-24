"""Single view of t-SNE coverage and frequency. Run from ring_expanded."""
from figures import np, plt, cKDTree, BASE, REGIONS, inside, NAMES, GAP, label, panel, INK, MUTED
from matplotlib import colors, cm, ticker
from matplotlib.patches import Rectangle
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json

RADIUS = 3.0  # same t-SNE coordinate units for all terrains
region = REGIONS['中央偏下']
stats = json.loads(Path('region_counts.json').read_text())['中央偏下']['expanded']
records = np.load('expanded.npz')['records']
xy = np.load('fixed_tsne.npz')['xy'].astype(float)
sel = np.load('fixed_selection.npz')['keep']
labels = records[:,4].astype(int)
assert np.array_equal(xy[:BASE],np.load('../cmd_grid/ring_tsne.npz')['xy'])
assert np.array_equal(np.bincount(labels),np.full(6,12000))
assert (np.bincount(labels*125+records[:,5].astype(int),minlength=750)==96).all()
assert (records[:,8]==1).all()
a=xy[:BASE]
scale=1.06*np.ptp(a,axis=0).max()
p=(xy-(a.min(0)+a.max(0))*.5)/scale
assert np.max(np.abs(p)) < .65
freq=np.zeros(len(labels),dtype=int)
for i in range(6):
    raw=labels==i
    shown=raw&sel
    freq[shown]=cKDTree(xy[raw]).query_ball_point(xy[shown],r=RADIUS,return_length=True)
    assert cKDTree(p[shown]).query(p[raw])[0].max()<=GAP
    assert np.count_nonzero(raw&inside(p,region))==stats[i]
    for k in np.flatnonzero(shown)[::80]:
        assert np.sum(((xy[raw]-xy[k])**2).sum(axis=1)<=RADIUS**2)==freq[k]
    print(NAMES[i],shown.sum(),freq[shown].min(),freq[shown].max(),stats[i])

assert freq[sel].min()==1 and freq[sel].max()<=200
cmap=colors.LinearSegmentedColormap.from_list('frequency',[
    (0.,'#a6cfdf'),(.23,'#72bdc9'),(.40,'#289ca9'),(.58,'#11669a'),
    (.79,'#273570'),(1.,'#170c35')],N=512)
norm=colors.PowerNorm(gamma=.36,vmin=1,vmax=200)
fig=plt.figure(figsize=(13.3,10.65))
label(fig,.36,10.22,'Go2    /    单帧 Action 的覆盖范围与使用偏好',19,INK,True)
label(fig,.37,9.78,'仅取地块环带    ·    各地形 12,000 帧    ·    125 组速度指令等量采样',11.5,MUTED)
label(fig,8.5,10.34,'代表点附近的原始帧数',11,INK,True)
bar=fig.add_axes([8.53/13.3,10.02/10.65,4.31/13.3,.135/10.65])
cb=fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=bar,orientation='horizontal',
                ticks=[1,5,10,20,40,80,120,200])
cb.ax.xaxis.set_minor_locator(ticker.NullLocator())
cb.ax.tick_params(labelsize=9.5,length=2.4,pad=3,width=.65)
cb.outline.set_visible(False)

for j in range(6):
    x=.35+(j%3)*4.29
    y=5.16-(j//3)*4.50
    s=4.02
    mask=(labels==j)&sel
    label(fig,x+.03,y+s+.18,NAMES[j],14,INK,True)
    ratio=(Decimal(int(stats[j]))/Decimal(120)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    label(fig,x+s-.02,y+s+.18,f'框内  {stats[j]:,} 帧   /   {ratio}%',10.7,MUTED,False,'right')
    ax=panel(fig,x,y,s)
    dots=ax.scatter(*p[mask].T,c=freq[mask],cmap=cmap,norm=norm,
                    s=7.9,linewidths=0)
    assert np.array_equal(dots.get_offsets(),p[mask])
    assert np.array_equal(dots.get_array(),freq[mask])
    x0,x1,y0,y1=region
    for lw,col in [(1.9,'white'),(.92,'#bb5c26')]:
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,lw=lw,edgecolor=col,ls=(0,(4,2))))
label(fig,.37,.30,'点的位置显示采样范围，颜色越深，附近的原始样本越多。六图共用 t-SNE 坐标和色标，橙框标出正阶梯原图中央偏下的稀疏区。',10.7,MUTED)
fig.savefig('range_preference.png',dpi=210,facecolor='white')
plt.close(fig)
