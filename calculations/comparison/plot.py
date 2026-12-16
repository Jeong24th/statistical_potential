"""Plot the shell searches and independent-control comparisons as vector PDFs."""
from pathlib import Path
import json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter

HERE=Path(__file__).resolve().parent
ink="#162d40"
blue="#155d8d"
red="#a64123"
teal="#087e75"
plt.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans", "font.size":9,
    "axes.spines.top":False, "axes.spines.right":False,"axes.linewidth":0.7,
    "axes.edgecolor":ink,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
    "ytick.color":ink,"legend.frameon":False,"lines.solid_capstyle":"round"})

def shells(folder):
    a,b,c=json.loads((HERE.parent/"shells"/"shell_minima.json").read_text())["cases"]
    configs=[a["lowest"],b["lowest"],c["lowest"],c["lowest_3_7_11"]]
    fig,axs=plt.subplots(1,4,figsize=(7.25,2.2))
    fig.subplots_adjust(left=.01,right=.99,top=.79,bottom=.14,wspace=.04)
    titles=[r"$N=15,\ \varphi=2/3$", r"$N=15,\ \varphi=1/2$",
            r"$N=21,\ \varphi=2$",r"$N=21,\ \varphi=2$"]
    for j,(ax,cfg) in enumerate(zip(axs,configs)):
        xy=np.array(cfg["xy"])
        xy=xy[np.argsort(np.linalg.norm(xy,axis=1))]
        k=0
        for n,r,col,marker in zip(map(int,cfg["occupation"].split("+")),cfg["mean_radii"],
                                   [red,teal,blue],["D","s","o"]):
            if r>.2: ax.add_patch(Circle((0,0),r,fill=False,linewidth=.75,edgecolor=col,alpha=.46))
            ax.scatter(*xy[k:k+n].T,s=24,c=col,marker=marker,edgecolor="white",lw=.5,zorder=3)
            k+=n
        ax.set(xlim=(-2.65,2.65),ylim=(-2.65,2.65),aspect="equal")
        ax.axis("off")
        ax.set_title(titles[j],pad=5,fontsize=10)
        ax.text(.5,-.08,"$"+cfg["occupation"]+"$",ha="center",va="top",transform=ax.transAxes,fontsize=10.5)
    fig.savefig(folder/"fig_SM_matched_shells.pdf",bbox_inches="tight",pad_inches=.035)
    plt.close(fig)

def controls(folder):
    t,p,q,d,lo,hi=np.loadtxt(HERE/"difference.csv",delimiter=",",skiprows=1).T
    tn,pn,qn,dn,ln,hn=np.loadtxt(HERE/"difference_noise.csv",delimiter=",",skiprows=1).T
    assert np.all(t==tn)
    fig,(a,b)=plt.subplots(1,2,figsize=(7.55,2.94))
    fig.subplots_adjust(left=.08,right=.985,top=.89,bottom=.18,wspace=.32)
    for ax in (a,b):
        ax.set(xlim=(.37,2.04),xticks=np.arange(.4,2.01,.4),xlabel=r"$k_{\rm B}T/\hbar\omega$")
        ax.tick_params(length=3,width=.65,pad=3)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(axis="y",color="#dce4e8",lw=.5,zorder=0)
    a.set(ylim=(-.009,.655),yticks=np.arange(0,.61,.1),ylabel=r"$P_{\rm att}$")
    a.set_title("(a)  Attractive strongest bond",loc="left",fontweight="semibold",fontsize=9.8)
    a.axhline(.5,color="#525b61",ls=":",lw=1)
    for y,col,m,lab in [(p,blue,"o","Fermi gas"),(q,red,"s","Independent draws")]:
        a.plot(t,y,color=col,marker=m,ms=3.6,lw=1.3,label=lab,mec="white",mew=.35)
    a.legend(loc="upper right",bbox_to_anchor=(1.04,1.02),fontsize=8.5,handlelength=1.5,handletextpad=.45)
    b.set(ylim=(-.245,.13),yticks=[-.2,-.1,0,.1],ylabel=r"$P_{\rm F}-P_{\rm ind}$")
    b.set_title("(b)  Difference at fixed temperature",loc="left",fontweight="semibold",fontsize=9.8)
    b.axhline(0,color="#525b61",ls=":",lw=1)
    for y,l,h,col,m,lab in [(d,lo,hi,blue,"o","No added noise"),(dn,ln,hn,teal,"^",r"$\sigma=0.15\,a_0$")]:
        b.fill_between(t,l,h,color=col,alpha=.17,lw=0)
        b.plot(t,y,color=col,lw=1.25,marker=m,ms=3.6,mec="white",mew=.3,label=lab)
    b.legend(loc="upper right",fontsize=8.5,handlelength=1.5,handletextpad=.45)
    fig.savefig(folder/"fig_SM_independent.pdf",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    shells(args.out)
    controls(args.out)
