import json
from plot_maps import plt, mpl, legend, COLORS, NAMES, np
from matplotlib.colors import LinearSegmentedColormap

data=json.load(open('order.json'))['terrain']
m=json.load(open('transitions.json'))['12']
p=np.array(m['forward'])
start=m['common']
fig,(left,right)=plt.subplots(1,2,figsize=(14,6.5),gridspec_kw={'width_ratios':[1.13,1]})
fig.subplots_adjust(left=.070,right=.96,bottom=.214,top=.755,wspace=.27)
fig.text(.037,.912,'Go2    /    六类地形上的动作节奏与先后顺序',fontsize=20,weight='bold')
fig.text(.037,.842,'4,416 段连续动作    ·    每段 1 秒    ·    50 Hz    ·    全程同一地块，平移指令不变',fontsize=12,color='#476078')
for ax in [left,right]:
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
left.grid(axis='y',color='#e0e8ee')
left.axhline(0,lw=1,color='#9eb1bc')
left.axvline(400,lw=1,color='#9eb1bc',linestyle='dashed')
for j,row in enumerate(data):
    left.plot(np.arange(31)*20,row['rho'],color=COLORS[j],lw=2.2)
    left.scatter([400],[row['rho'][20]],s=38,color=COLORS[j],edgecolors='white',linewidths=.6,zorder=10)
left.set(xlim=(0,600),ylim=(-.6,1.04),xlabel='时间间隔（毫秒）',ylabel='12 维动作自相关')
left.set_title('间隔多久后，动作重新相似？',fontsize=14,pad=12,loc='left')
left.legend(handles=legend,loc='lower left',bbox_to_anchor=(-.046,-.36),ncol=3,
            columnspacing=1.45,handletextpad=.1,frameon=False,fontsize=10)
right.set_title('从同一动作类别 A 出发，100 毫秒后到哪里？',fontsize=14,pad=12,loc='left')
right.grid(axis='x',color='#e0e8ee')
for j,(dest,offset,color) in enumerate([(8,-.175,'#177e88'),(10,.175,'#cf6335')]):
    values=p[:,start,dest]*100
    right.barh(np.arange(6)+offset,values,height=.29,color=color,label=['转向 B','转向 C'][j])
    baseline=np.array(m['shuffle_expected'])[:,start,dest]*100
    right.scatter(baseline,np.arange(6)+offset,marker='|',s=85,linewidths=2.3,
                  color='#192d43',zorder=3,label='打乱顺序的期望值' if j==0 else None)
    for i,val in enumerate(values):
        right.text(val+.7,i+offset,f'{val:.1f}%',va='center',ha='left',fontsize=10,color=color)
right.set(yticks=range(6),yticklabels=NAMES,xlim=(0,51),xticks=range(0,51,10),ylim=(5.55,-.55),xlabel='占全部 A 起点的比例（%）')
right.legend(loc='lower left',bbox_to_anchor=(-.02,-.30),frameon=False,ncol=3,fontsize=10)
fig.text(.55,.035,'A、B、C 为 12 类中的 3 类，未画其余去向。具体动作见报告。',fontsize=10,color='#476078')
fig.savefig('timing.png',dpi=155)
plt.close(fig)

cm=LinearSegmentedColormap.from_list('c',['#f5f8fa','#b4e0db','#258687','#153e56'])
fig,axes=plt.subplots(2,3,figsize=(13,9))
fig.subplots_adjust(left=.065,bottom=.12,right=.98,top=.84,wspace=.22,hspace=.29)
fig.text(.04,.931,'Go2    /    100 毫秒后的动作转移概率',fontsize=19,weight='bold')
fig.text(.04,.89,'每一行对应当前类别，每一列对应后续类别。有样本的行合计 100%，所有地形使用相同类别和色标。',fontsize=11)
names=['A','B','C']+list('DEFGHIJKL')
ids=[9,8,10]+[j for j in range(12) if j not in [9,8,10]]
for i,ax in enumerate(axes.flat):
    P=p[i][np.ix_(ids,ids)]
    missing=np.asarray(m['counts'])[i].sum(1)[ids]==0
    P[missing,:]=np.nan
    for row in np.flatnonzero(missing):
        ax.text(5.5,row,'无该类起点',ha='center',va='center',color='#637280',fontsize=8)
    im=ax.imshow(P,cmap=cm,vmin=0,vmax=.55,aspect='auto')
    ax.set(xticks=range(12),yticks=range(12),xticklabels=names,yticklabels=names)
    ax.tick_params(length=0,labelsize=9)
    ax.set_title(NAMES[i],color=COLORS[i],fontsize=13)
    for r,k in np.argwhere(P>=.15):
        ax.text(k,r,f'{100*P[r,k]:.0f}',color='white' if P[r,k]>.3 else '#163246',fontsize=8,ha='center',va='center')
    if i%3==0: ax.set_ylabel('当前动作')
bar=fig.colorbar(im,cax=fig.add_axes([.069,.057,.32,.015]),orientation='horizontal')
bar.set_ticks([0,.1,.2,.3,.4,.5,.55],labels=['0','10','20','30','40','50','≥55%'])
bar.ax.tick_params(labelsize=9)
fig.text(.44,.049,'仅标出 ≥15% 的概率（百分数）。稀有起点的估计波动较大，计数见数据文件。',fontsize=10)
fig.savefig('transitions.png',dpi=150)
