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
    # (a) retains the long-run estimate. Both conditions in (b,c) use short runs.
    a_data = np.genfromtxt(HERE/"difference.csv", delimiter=",", names=True)
    paired = np.genfromtxt(HERE/"paired.csv", delimiter=",", names=True)
    t = paired["T"]
    np.testing.assert_array_equal(a_data["T"], t)
    fig, axes = plt.subplots(1, 3, figsize=(8.70, 2.91))
    fig.subplots_adjust(left=.070, right=.987, top=.862, bottom=.195, wspace=.42)
    for ax, title in zip(axes, ("(a)  Bond probability", "(b)  Gas minus control",
                                "(c)  Effect of imaging noise")):
        ax.set(xlim=(.355, 2.045), xticks=np.arange(.4, 2.01, .4),
               xlabel=r"$\tau = k_{\rm B}T/(\hbar\omega)$")
        ax.set_title(title, loc="left", pad=7, fontsize=10.2, fontweight="semibold")
        ax.tick_params(length=3, width=.65, pad=2, labelsize=8.9)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(axis="y", color="#dce4e8", lw=.55)
        ax.set_axisbelow(True)
    a,b,c = axes
    a.set(ylim=(-.014,.682), yticks=np.arange(0,.61,.1), ylabel=r"$P_{\rm att}$")
    a.axhline(.5, color="#525b61", ls=":", lw=1)
    line = dict(ms=3.9, lw=1.25, mec="white", mew=.36)
    for key,col,m,lab in [("P_F",blue,"o","Fermi gas"),("P_ind",red,"s","Independent")]:
        a.plot(t, a_data[key], color=col, marker=m, label=lab, **line)
    b.set(ylim=(-.25,.16), yticks=[-.2,-.1,0,.1], ylabel=r"$\Delta_{\sigma}$")
    c.set(ylim=(-.108,.108), yticks=[-.1,-.05,0,.05,.1], ylabel=r"$\Delta_{\sigma}-\Delta_0$")
    for ax in (b,c):
        ax.axhline(0, color="#485967", ls="--", lw=.9)
    for ax, key, col, m, lab in [(b, "D0", blue, "o", r"$\sigma=0$"),
                                 (b, "D015", teal, "^", r"$\sigma=0.15\,a_0$"),
                                 (c, "change", "#774580", "o", None)]:
        ax.fill_between(t, paired[key+"_lo"], paired[key+"_hi"], color=col, alpha=.17, lw=0)
        ax.plot(t, paired[key], color=col, marker=m, label=lab, **line)
    for ax in (a,b):
        ax.legend(loc="upper right", bbox_to_anchor=(1.045,1.05), fontsize=8.8,
                  handlelength=1.25, handletextpad=.35, labelspacing=.3)
    fig.savefig(folder/"fig_SM_independent.pdf", bbox_inches="tight", pad_inches=.045)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    shells(args.out)
    controls(args.out)
