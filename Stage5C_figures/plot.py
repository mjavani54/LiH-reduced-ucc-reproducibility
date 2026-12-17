"""Run with Python, NumPy and Matplotlib. All energies in mHa, R in angstrom."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent
def data(s):
 with (P/(s+".csv")).open() as f:return list(csv.DictReader(f))
def nums(rows,k):return np.array([float(x[k]) for x in rows])
blue="#005C8C";red="#BA470D";ink="#243843";green="#008072"
mpl.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#78858B","text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold","axes.titlesize":10,"legend.frameon":False,"legend.fontsize":8,"lines.markersize":5,"pdf.fonttype":42,"svg.fonttype":"none"})
def pair(titles,y,ht=2.95):
 f,axs=plt.subplots(1,2,figsize=(6.65,ht),layout="constrained")
 for ax,t in zip(axs,titles):
  ax.set_title(t,loc="left",pad=8)
  ax.grid(axis="y",color="#DFE5E7",lw=.6);ax.set_axisbelow(True)
  ax.set_xlabel("Bond length (Å)")
  ax.tick_params(length=3)
 axs[0].set_ylabel(y)
 return axs
def save(n):
 for ext in ["png","pdf","svg"]:plt.savefig(P/f"Figure_{n}.{ext}",dpi=600)
 plt.close()
def curve(ax,rows,k,style,c,l):
 ax.plot(nums(rows,"R"),nums(rows,k),style,color=c,label=l,lw=1.45)
def rule(ax,y):
 ax.axhline(y,color=ink,lw=1,ls=(0,(3,2)))
a,b=pair(["(a)  Direct score · 47 factors","(b)  Frozen supports · validation"],"Absolute error (mHa)")
for ax,n,curves in [(a,"direct",[("raw","o-",blue,"Original"),("zero","s--",red,"Singles zeroed")]),(b,"validation",[("A38","o-",blue,"38 · three anchors"),("B40","s--",red,"40 · one anchor")])]:
 for spec in curves:curve(ax,data(n),*spec)
 ax.legend(loc="upper left")
 ax.set_xlabel("Li–H distance (Å)")
rule(a,1.6);a.set_ylim(-.25,5.25);a.text(1.4,1.76,"1.6",fontsize=8)
b.set_yscale("log");rule(b,.05);b.set_ylim(.005,1.25);b.set_yticks([.01,.05,.1,.5,1],["0.01","0.05","0.1","0.5","1"])
save(1)
a,b=pair(["(a)  Shared 32 factors · 3.0 Å","(b)  Four block backgrounds"],"Absolute error (mHa)")
r=data("interaction");t=r[4]
for l,v,i,c in [("S absent",["neither","D"],"s--",red),("S present",["S","both"],"o-",blue)]:
 y=[float(t[k]) for k in v]
 a.plot([0,1],y,i,color=c,label=l)
 for j,z in enumerate(y):a.text(j,z+.032,f"{z:.4f}",ha="center",color=c,fontsize=8)
a.set(xticks=[0,1],xticklabels=["D absent","D present"],xlim=(-.23,1.23),ylim=(0,.82),xlabel="Doubles block")
a.legend(loc="center")
for j,(ls,c,l) in enumerate([("o-",blue,"Neither"),("s--",red,"8-factor block"),("^:",ink,"2-factor block"),("x-.",green,"Both")]):
 curve(b,r[j*5:j*5+5],"contrast",ls,c,l)
b.set_ylabel("Interaction (mHa)");b.set_xlabel("Li–H distance (Å)");b.legend(loc="lower left",fontsize=7.4)
save(2)
axs=pair(["(a)  Linear H₄","(b)  Linear BeH₂"],"Absolute error (mHa)")
for ax,s,k,f in zip(axs,["H4","BeH2"],[10,12],[26,92]):
 r=[x for x in data("controls") if x["system"]==s]
 ax.set_yscale("log");ax.set_ylim(.009,18)
 rule(ax,1.6)
 curve(ax,r,"ranked","s--",red,f"Ranked ({k})")
 curve(ax,r,"full","o-",blue,f"Full ({f})")
 ax.set_xlabel("H–H distance (Å)" if s=="H4" else "Be–H distance (Å)")
 ax.set_yticks([.01,.1,1,1.6,10],["0.01","0.1","1","1.6","10"])
 ax.legend(loc="lower right")
save(3)
axs=pair(["(a)  1.6 mHa target","(b)  0.05 mHa target"],"CX ratio: LiH-38 / ADAPT",2.85)
for ax,t in zip(axs,["chem","tight"]):
 rule(ax,1)
 for j,(v,c,m) in enumerate([("2.5.2",blue,"o"),("2.6.3",red,"s")]):
  for i,top in enumerate(["all","line","heavy"]):
   r=[x for x in data("cx") if (x["version"],x["topology"],x["threshold"])==(v,top,t)]
   x=i+(j-.5)*.32
   y=nums(r,"ratio")
   ax.vlines(x,min(y),max(y),lw=1.2,color=c)
   ax.plot(x,np.median(y),m,color=c,label="Qiskit "+v if i==0 else None)
 ax.set(xticks=range(3),xticklabels=["All-to-all","Path","Heavy-hex"],xlabel="Connectivity",xlim=(-.52,2.52))
 ax.set_ylim((0,7.5) if t=="chem" else (.55,2.3))
 ax.legend(loc="upper left",fontsize=7.6,ncol=2,columnspacing=.6,handletextpad=.2)
save(4)
