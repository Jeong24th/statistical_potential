"""Exact N=3 equilibrium triangle probabilities for Fig. S23. No input files."""
from pathlib import Path
import csv, argparse, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def probability(t, sigma=0.0):
    """t = kBT/(hbar omega); independent Gaussian localization width in units a0."""
    if t < 0 or sigma < 0:
        raise ValueError("Expected a nonnegative temperature and width")
    phi = 1.0 / t if t else math.inf
    q = math.exp(-phi)
    z = -math.expm1(-phi) / math.sqrt(1 + q + q*q)
    fraction = 9*z*z/(8*(1+z)**2*(2-z*z))
    if sigma:
        tau = math.tanh(phi/2)
        h, eps = tau**2, 2*tau*sigma**2
        zs = 2*math.sqrt((h+eps)/(3+h+4*eps))
        # Rationalize (1-zs)/(1-z) to include the T -> 0 limit exactly.
        fraction *= ((3+h)*(1+z)/((3+h+4*eps)*(1+zs)))**2
    return 0.75-fraction

def draw(out):
    with plt.rc_context({'font.size':10,'pdf.fonttype':42, 'axes.linewidth':.7}):
        t=np.geomspace(.08,12,701)
        fig,(p,d)=plt.subplots(1,2,figsize=(7.1,2.73),layout='constrained')
        base=np.array([probability(x) for x in t])
        assert (np.diff(base)>0).all()
        p.plot(t,base,color='#174E78',lw=2.0)
        p.axhline(.75,color='#4E5D66',lw=1,ls=':')
        p.axhline(15/32,color='#4E5D66',lw=1,ls=':')
        p.text(.09,.742,r'$3/4$',va='top',fontsize=9)
        p.text(10,.478,r'$15/32$',ha='right',fontsize=9)
        p.plot([.5],[probability(.5)],'o',ms=5,color='#174E78')
        p.annotate(r'$0.58448$',(.5,probability(.5)),xytext=(13,-8),textcoords='offset points',fontsize=9)
        p.set(ylabel=r'$P_{\rm obtuse}$',ylim=(.451,.772),yticks=[.5,.55,.6,.65,.7,.75])
        for s,c,ls in [(.2,'#B94F26','-'),(.1,'#007469','--')]:
            dp=np.array([probability(x,s) for x in t])-base
            assert np.min(dp)>=-1e-12 and np.max(dp)<.041
            d.plot(t,dp,color=c,lw=1.8,ls=ls,label=rf'$\sigma={s}\,a_0$')
        d.legend(fontsize=9,loc='upper right',frameon=False)
        d.set(ylabel=r'$P_{\sigma}-P_{\rm obtuse}$',ylim=(-.002,.045),yticks=[0,.01,.02,.03,.04])
        for axis,title in [(p,'(a)  Obtuse triangles'),(d,'(b)  Effect of position errors')]:
            axis.set(xscale='log',xlim=(.08,12),xlabel=r'$k_{\rm B}T/(\hbar\omega)$')
            axis.tick_params(labelsize=9)
            axis.set_title(title,loc='left',fontsize=10,weight='semibold')
            axis.set_xticks([.1,.2,.5,1,2,5,10],labels=['0.1','0.2','0.5','1','2','5','10'])
            axis.grid(alpha=.18,linewidth=.6)
        out=Path(out)
        out.mkdir(parents=True,exist_ok=True)
        fig.savefig(out/'fig_SM_N3_obtuse.pdf')
        plt.close(fig)

def tabulate(path):
    with Path(path).open("w",newline='',encoding="ascii") as f:
        w=csv.writer(f)
        w.writerow(['t','P_obtuse','P_sigma_0.1','P_sigma_0.15','P_sigma_0.2'])
        for t in (0,.1,.15,.2,.25,.3,.35,.4,.5,.6,.7,.8,1,1.25,1.5,2,3,5,10,math.inf):
            w.writerow([t,*(format(probability(t,s),'.15g') for s in (0,.1,.15,.2))])
    for s in (0,.1,.15,.2):
        assert abs(probability(0,s)-(.75-9/(32*(1+2*s*s)**2)))<2e-15
        assert probability(math.inf,s)==.75

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('figures'))
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    draw(args.out)
    if args.csv:tabulate(args.csv)
