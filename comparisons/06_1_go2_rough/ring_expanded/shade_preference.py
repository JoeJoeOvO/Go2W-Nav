"""Uniformly spaced observations over a shared-scale shading of local sample mass."""
from figures import np, plt, cKDTree, BASE, REGIONS, inside, NAMES, COLORS, GAP, label, panel, INK, MUTED
from scipy.ndimage import gaussian_filter
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json

RADIUS, SIGMA = 3., 1.
MAX_PCT = 1.6
POWER = .63
N = 720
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
q=((np.arange(N)+.5)/N-.5)*1.3
centres=np.stack(np.meshgrid(q,q),-1)*scale

def lightness(rgb):
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    return 116*np.cbrt(linear@np.array([.2126,.7152,.0722]))-16

def ramp(color):
    # Match perceptual lightness (CIELAB L*) at each weight across all six hues.
    rgb=np.array(to_rgb(color))
    path=np.vstack((np.linspace(np.ones(3),rgb,1025),np.linspace(rgb,np.zeros(3),1025)[1:]))
    levels=lightness(path)[::-1]
    target=np.linspace(100,27,2049)
    lut=np.column_stack([np.interp(target,levels,c[::-1]) for c in path.T])
    assert abs(lightness(lut)-target).max()<.001
    return lut

def mass(i):
    raw=labels==i
    mask=raw&sel
    assert cKDTree(p[mask]).query(p[raw])[0].max()<=GAP
    assert np.count_nonzero(raw&inside(p,region))==stats[i]
    pts=p[raw]*scale
    counts=cKDTree(pts).query_ball_point(centres,r=RADIUS,return_length=True,workers=5)
    for y,x in [(N//2,N//2),np.unravel_index(counts.argmax(),counts.shape),(290,245)]:
        assert np.sum(((pts-centres[y,x])**2).sum(1)<=RADIUS**2)==counts[y,x]
    weight=gaussian_filter(counts.astype(float),SIGMA*N/(1.3*scale))*100/len(pts)
    assert weight.min()>=0 and weight.max()<=MAX_PCT
    print(NAMES[i],mask.sum(),'peak %',round(weight.max(),3),'inside',stats[i])
    return weight

fig=plt.figure(figsize=(13.3,10.85))
label(fig,.36,10.43,'Go2    /    单帧 Action 的覆盖范围与使用偏好',18.7,INK,True)
label(fig,.37,9.98,'实心点显示覆盖范围，阴影越深，附近的动作出现得越频繁。',11.7,MUTED)
luts=[ramp(color) for color in COLORS]
label(fig,8.37,10.62,'局部样本占比',10.5,INK,True)
bar=fig.add_axes([8.4/13.3,10.03/10.85,4.35/13.3,.43/10.85])
bar.imshow(np.stack(luts),aspect='auto',extent=[0,1,0,6],interpolation='nearest')
ticks=np.array([0,.1,.25,.5,.8,1.2,1.6])
bar.set_xticks((ticks/MAX_PCT)**POWER,[f'{v:g}%' for v in ticks])
bar.set_yticks([])
bar.tick_params(labelsize=9.3,length=2.4,pad=3,width=.65)
for j in range(6):
    x=.35+(j%3)*4.29
    y=5.16-(j//3)*4.50
    s=4.02
    mask=(labels==j)&sel
    label(fig,x+.03,y+s+.18,NAMES[j],14,COLORS[j],True)
    ratio=(Decimal(int(stats[j]))/Decimal(120)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    label(fig,x+s-.02,y+s+.18,f'框内  {stats[j]:,} 帧   /   {ratio}%',10.7,MUTED,False,'right')
    ax=panel(fig,x,y,s)
    field=mass(j)
    rgb=luts[j][np.rint((field/MAX_PCT)**POWER*2048).astype(int)]
    ax.imshow(rgb,origin='lower',extent=[-.65,.65,-.65,.65],interpolation='bilinear')
    dots=ax.scatter(*p[mask].T,c=COLORS[j],s=3.9,linewidths=.22,edgecolors='white')
    assert np.array_equal(dots.get_offsets(),p[mask])
    x0,x1,y0,y1=region
    for lw,col in [(1.95,'white'),(.85,'#333c46')]:
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,lw=lw,edgecolor=col,ls=(0,(4,2)),zorder=4))
label(fig,.37,.30,'每类 12,000 帧，125 组速度指令等量采样，仅取地块环带。六图共用 t-SNE 坐标和权重刻度，虚线框标出正阶梯原图中的稀疏区。',10.5,MUTED)
fig.savefig('shaded_preference.png',dpi=210,facecolor='white')
plt.close(fig)
