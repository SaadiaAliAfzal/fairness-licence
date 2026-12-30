"""Draws the four figures from out_models*.csv. Run from this folder: python make_figures.py"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(sys.path[0])
import analyse as an
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':400,'savefig.bbox':'tight'})
m=an.load(); planted=m.cond.isin(['flip','remove','proxy','fault'])
fig,ax=plt.subplots(figsize=(3.3,3.6)); ax.set_xlim(0,10); ax.set_ylim(0,13.6); ax.axis('off')
def box(x,y,w,t,c,ls='-'):
    ax.add_patch(FancyBboxPatch((x,y),w,1.1,boxstyle='round,pad=0.02,rounding_size=0.15',fc=c,ec='#444444',lw=.8,ls=ls)); ax.text(x+w/2,y+.55,t,ha='center',va='center',fontsize=7)
def arrow(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.8))
box(.1,12.4,9.8,'Risk score → limit L: 0.15 / 0.10 / 0.05 / 0.03','#EAF2E3')
arrow((3,12.4),(3,11.5))
G=[('1 Data: 30+ per cell','Hold'),('2 Direct use of group','Refit without it'),('3 Gap certified ≤ L','Repair or hold'),('4 Silent trial ≤ L','Do not release'),('5 Small release, appeals','Human review'),('6 Ongoing watch','Switch off')]
for i,(a,b) in enumerate(G):
    y=10.4-i*2; ls='--' if i>=4 else '-'
    box(.1,y,5.7,a,'#E8EEF6',ls); box(6.9,y,3.0,b,'#FBEDE4',ls); arrow((5.8,y+.55),(6.9,y+.55)); ax.text(6.35,y+.72,'fail',ha='center',fontsize=7)
    if i<5: arrow((3,y),(3,y-.9)); ax.text(3.2,y-.6,'pass',fontsize=7)
fig.savefig('r_fig1_method.png')
plt.close(fig)

STY={'One-time':('#B2452B','o','-'),'Toolkit':('#C98A1B','s','--'),'Gates 1-3':('#6A4C93','^','-.'),'Gates 1-4':('#1F4E79','D','-'),'Pooled':('#5F8F6B','v',':')}
lim=[round(.02+.01*i,2) for i in range(19)]
sw=pd.concat([an.summary(m,l,planted).assign(limit=l) for l in lim]); sw['unfair_share']=sw.unfair_released/sw.released; sw['fair_share']=sw.fair_released/sw.fair_candidates
sw.to_csv('limit_sweep.csv',index=False)
fig,axs=plt.subplots(2,1,figsize=(3.3,4.0),sharex=True)
for k,(c,mk,ls) in STY.items():
    d=sw[sw.rule==k]; axs[0].plot(d.limit,d.unfair_share.where(d.released>=10)*100,color=c,marker=mk,ls=ls,ms=3,lw=1.1,label=k); axs[1].plot(d.limit,d.fair_share*100,color=c,marker=mk,ls=ls,ms=3,lw=1.1)
for a in axs:
    for x in (.03,.05,.10,.15): a.axvline(x,color='#999999',ls=':',lw=.8,zorder=0)
    a.set_ylim(-4,104); a.set_xlim(.012,.208)
axs[0].set_ylabel('Unfair among released (%)'); axs[1].set_ylabel('Fair models released (%)'); axs[1].set_xlabel('Limit on the error-rate gap'); axs[1].set_xticks([.03,.05,.10,.15,.20])
axs[0].legend(loc='lower center',bbox_to_anchor=(.45,1.0),ncol=3,handletextpad=.3,columnspacing=.7)
fig.savefig('r_fig3_limits.png')
plt.close(fig)

e=m[m.cond!='audit'].groupby(['cond','strength']).o_f_gap.mean()
fig,ax=plt.subplots(figsize=(3.2,2.5))
for c,lab,col,mk in [('proxy','Hidden proxy','#6A4C93','^'),('flip','Flipped labels','#B2452B','o'),('remove','Removed rows','#C98A1B','s'),('fault','Later record fault','#1F4E79','D')]:
    ax.plot([0,.2,.4,.6],[e[('clean',0)]]+[e[(c,s)] for s in (.2,.4,.6)],marker=mk,color=col,label=lab,ms=4,lw=1.2)
ax.set_xticks([0,.2,.4,.6]); ax.set_xlabel('Strength of planted bias'); ax.set_ylabel('Mean later gap'); ax.set_ylim(0,.75)
ax.legend(loc='lower center',bbox_to_anchor=(.45,1.0),ncol=2)
fig.savefig('r_fig2_planted.png')
plt.close(fig)

need={.15:131,.10:295,.05:1189,.03:3281}
g=m.groupby('setting').m_h_cell.median().sort_values()
fig,ax=plt.subplots(figsize=(3.2,2.4))
for i,(s,v) in enumerate(g.items()):
    n=need[an.LEVEL[s.split(',')[0]]]; ax.barh(i,v,color='#9FB3CF' if v>=n else '#D9B8AE',edgecolor='#333333',lw=.5,hatch='' if v>=n else '//'); ax.plot([n,n],[i-.4,i+.4],color='k',lw=2)
ax.set_xscale('log'); ax.set_xticks([30,100,300,1000,3000],['30','100','300','1000','3000']); ax.set_xlim(20,6000); ax.set_yticks(range(len(g)),g.index); ax.set_xlabel('Cases in smallest test cell')
ax.plot([],[],color='k',lw=2,label='cases needed'); ax.legend(loc='lower center',bbox_to_anchor=(.4,1.0))
fig.savefig('r_fig4_data.png')
plt.close(fig)
