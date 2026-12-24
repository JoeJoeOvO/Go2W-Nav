"""Generate the two research figures in this directory."""
from analyze import load,balanced
from pathlib import Path
import numpy as np
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                     'text.color':'#172c43','axes.labelcolor':'#172c43','xtick.color':'#405572',
                     'ytick.color':'#405572','font.size':11})
names=['正阶梯','倒阶梯','方块','随机粗糙','正坡','倒坡']
colors=['#ce4230','#ec9014','#6949b5','#248c64','#1074bb','#26364c']
m=json.loads(Path('metrics.json').read_text())
n=m['all']['n']
fig,axes=plt.subplots(1,2,figsize=(12,6))
fig.subplots_adjust(top=.77,bottom=.17,left=.085,right=.97,wspace=.24)
cmap=LinearSegmentedColormap.from_list('overlap',['#f8eee4','#c4e7df','#66b6ae','#137876','#07394b'])
for ax,key,title in zip(axes,['all','band'],['全部有效采样','运动指令下的地块中间区域']):
    h=np.array(m[key]['overlap'])*100
    np.fill_diagonal(h,np.nan)
    ax.imshow(h,vmin=55,vmax=95,cmap=cmap)
    ax.set_xticks(range(6),names,fontsize=10)
    ax.set_yticks(range(6),names,fontsize=10)
    ax.tick_params(length=0,pad=6)
    ax.set_aspect('auto')
    ax.set_title(title,fontsize=14,pad=10)
    for i,j in np.ndindex(h.shape):
        v=h[i,j]
        ax.text(j,i,'—' if i==j else f'{v:.1f}',ha='center',va='center',color='white' if v>79 else '#14293b',fontsize=12)
    for spine in ax.spines.values(): spine.set_visible(False)
fig.text(.04,.921,'Go2 在六类 Rough 地形上的单关节动作重叠率',fontsize=20,weight='bold')
fig.text(.04,.86,f'三张地图各取每类 {n} 帧，按 12 个关节平均。数值为百分比，颜色越深表示分布越接近。',fontsize=12)
fig.text(.04,.046,'右图只保留平移指令 ≥ 0.2 m/s、机身距地块中心的最大轴向距离为 1.6 至 2.8 m 的帧。重叠率不代表通行成功率。',fontsize=10)
fig.savefig('overlap.png',dpi=160)
plt.close(fig)
groups=[load(i)[2]['all'] for i in [42,43,44]]
X=np.stack([balanced(g,n,np.random.default_rng(123)) for g in groups]).reshape(3,6,n,15).transpose(1,0,2,3).reshape(6,-1,15)
fig,axes=plt.subplots(3,4,figsize=(13,8))
fig.subplots_adjust(left=.067,right=.98,top=.79,bottom=.12,hspace=.55,wspace=.26)
for j,ax in enumerate(axes.flat):
    values=X[:,:,j]
    lo,hi=np.quantile(values,[.003,.997])
    edges=np.linspace(lo,hi,61)
    for vals,col,label in zip(values,colors,names):
        y=np.histogram(vals,bins=edges)[0]/len(vals)/np.diff(edges)
        ax.plot((edges[1:]+edges[:-1])/2,gaussian_filter1d(y,1.4),color=col,lw=1.65,alpha=.91,label=label)
    ax.set_title(['左前','右前','左后','右后'][j%4]+' · '+['髋','大腿','小腿'][j//4],fontsize=12,pad=5)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',color='#dce5eb',lw=.6)
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color('#bcc9d0')
    ax.tick_params(length=0,labelsize=9)
fig.text(.045,.93,'Go2 原生 Rough 策略的 12 维动作分布',fontsize=21,weight='bold')
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=6,loc='upper left',bbox_to_anchor=(.035,.906),frameon=False)
fig.text(.045,.035,'横轴为策略直接输出，纵轴为概率密度。各关节显示合并样本的 0.3% 至 99.7% 分位区间，仅为绘图做平滑，统计使用未平滑数据。',fontsize=10)
fig.savefig('actions.png',dpi=150)
