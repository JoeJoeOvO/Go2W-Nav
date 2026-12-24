from cohort import np, NAMES, TIMES
from plot_maps import plt, mpl
import json,csv

m=json.load(open('metrics.json'))
dense=json.load(open('dense.json'))['long']
ring=json.load(open('ring.json'))
u=m['two_seconds']
means=np.array(u['main']['mean']).mean(2)*100
dense_mean=np.array(dense['mean'])*100
pairs=dense_mean[:,3:].T
ring_start=np.array(ring['initial']['mean'])[:,2]*100
ring_all=np.array(ring['whole']['mean'])[:,2]*100
labels=['单帧','40','100','200','400','600','800','1000','1500','2000']
with open('summary.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['首尾间隔_ms','帧数','维数','主分析_5近邻_pct','主分析_10近邻_pct','主分析_20近邻_pct',
                     '加密采样_20近邻_pct','仅起点在环带_20近邻_pct','全程在环带_20近邻_pct','主分析全程留在环带比例_pct']
                     +[NAMES[i]+'-'+NAMES[j]+'_加密采样_20近邻_pct' for i,j in m['pairs']])
    for k,t in enumerate(TIMES):
        writer.writerow([t,t//20+1,12*(t//20+1)]+list(np.round(np.r_[means[k],dense_mean[k,2],
                         ring_start[k],ring_all[k],ring['main_whole'][k]*100,pairs[:,k]],4)))
fig,axes=plt.subplots(1,2,figsize=(14.2,5.6))
fig.subplots_adjust(left=.062,right=.977,top=.72,bottom=.24,wspace=.18)
fig.text(.036,.89,'时间窗口变长后，跨地形近邻占比只小幅下降',fontsize=19,weight='bold')
fig.text(.036,.805,'三张地图轮流作查询集，按地形等权平均。曲线表示 20 个最近邻中来自其他地形的比例。',fontsize=12,color='#516577')
for ax in axes:
    ax.set(xlim=(-.32,9.32),xticks=range(10),xticklabels=labels)
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.grid(axis='y',color='#dfe7ee')
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_xlabel('时间窗口（毫秒，按测试档位排列）',labelpad=10)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100,decimals=0))
ax=axes[0]
ax.set_title('固定同一批 2,151 个起点',loc='left',fontsize=13,pad=9,weight='bold')
ax.plot(means[:,2],color='#006d75',marker='o',lw=2.3,ms=6)
ax.set(ylim=(74,78),yticks=range(74,79))
for j in [0,2,4,7,9]:
    ax.annotate(f'{means[j,2]:.2f}%',(j,means[j,2]),xytext=(0,10),textcoords='offset points',ha='center',color='#006d75',fontsize=10)
ax=axes[1]
ax.set_title('位置对照，两组使用相同大小的参考集',loc='left',fontsize=13,pad=9,weight='bold')
ax.set(ylim=(70,74),yticks=range(70,75))
for values,color,label,mark in [(ring_start,'#637a98','只限制起点','o'),(ring_all,'#b44b26','全程在环带','s')]:
    ax.plot(values,color=color,label=label,lw=2,marker=mark,ms=5)
ax.legend(loc='lower left',frameon=False,ncol=2,fontsize=10)
fig.text(.034,.039,'左图每类参考片段 36 段。右图加密采样，每类参考片段 80 段。参考集大小会影响绝对值，请在同一图内比较变化。',color='#526779',fontsize=10)
fig.savefig('trend.png',dpi=150)
plt.close(fig)
fig,ax=plt.subplots(figsize=(12.5,8.3))
fig.subplots_adjust(left=.204,right=.97,bottom=.14,top=.806)
fig.text(.037,.924,'15 对地形的动作序列重叠程度',fontsize=20,weight='bold')
fig.text(.037,.862,'每次只比较两类地形，显示 20 个近邻中另一地形所占的百分比。完全混合时约为 50%。',fontsize=12,color='#465d73')
ix=np.argsort(-pairs[:,0])
names=[NAMES[i]+'  /  '+NAMES[j] for i,j in m['pairs']]
cm=mpl.colors.LinearSegmentedColormap.from_list('mix',['#f8ece0','#e8e9df','#addbd8','#398b8b','#10415b'])
ax.imshow(pairs[ix],vmin=7,vmax=51,cmap=cm,aspect='auto')
ax.set(xticks=range(10),xticklabels=labels,yticks=range(15),yticklabels=[names[j] for j in ix])
ax.xaxis.tick_top()
ax.tick_params(length=0,pad=7)
for i,j in np.ndindex(pairs.shape):
    val=pairs[ix[i],j]
    ax.text(j,i,f'{val:.1f}',ha='center',va='center',fontsize=10,color='#fff' if val>37 else '#163248')
fig.text(.038,.069,'列为时间窗口（毫秒），行按单帧结果排序。使用加密采样，每张地图每类 167 个起点。参考地图与查询地图分开。',fontsize=10,color='#405572')
fig.savefig('pairs.png',dpi=150)
