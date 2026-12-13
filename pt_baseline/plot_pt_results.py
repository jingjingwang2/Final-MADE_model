"""Color figures for the supplementary PT/local comparison; no model selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_results(out):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    primary=['energy_per_spin','abs_m','stripe_strength']
    names=['Energy / spin','Absolute magnetization','Stripe strength']
    stats=pd.read_csv(out/'final_sampling_statistics.csv')
    fig,ax=plt.subplots(figsize=(7,3))
    for method,offset,color,marker in [('local_rerun',-.008,'#637587','s'),('parallel_tempering',.008,'#168B88','o')]:
        d=stats[(stats.method==method)&stats.observable.isin(primary)].groupby(['g','T']).diagnostic_thresholds_met.all().reset_index()
        for good in [True,False]:
            f=d[d.diagnostic_thresholds_met==good]
            ax.scatter(f['T'],f.g+offset,color=color if good else '#BE4C4D',marker=marker if good else 'x',s=36,label=method+(' pass' if good else ' fail'))
    ax.set(xlabel='Temperature T',ylabel='Coupling g',title='All primary observables and all three repeats');ax.legend(fontsize=7,ncol=2)
    save(fig,'01_primary_diagnostics')
    paired=pd.read_csv(out/'pt_vs_local_same_environment.csv')
    eligible=paired[paired.all_primary_all_repeats_both_methods_pass]
    fig,axes=plt.subplots(1,3,figsize=(9,3))
    for ax,obs,name in zip(axes,primary,names):
        d=eligible[eligible.observable==obs]
        ax.errorbar(d.mean_local,d.mean_pt,xerr=2*d.mcse_local,yerr=2*d.mcse_pt,fmt='o',color='#168B88',ms=3,elinewidth=.6)
        if len(d):
            lo=min(d.mean_local.min(),d.mean_pt.min());hi=max(d.mean_local.max(),d.mean_pt.max())
            ax.plot([lo,hi],[lo,hi],ls='--',color='#637587')
        ax.set(title=name,xlabel='Local mean',ylabel='PT mean')
    save(fig,'02_physical_agreement_eligible')
    fig,axes=plt.subplots(1,3,figsize=(9,3))
    for ax,obs,name in zip(axes,primary,names):
        d=eligible[eligible.observable==obs].groupby(['g','T']).ESS_per_second_ratio_pt_to_local.mean()
        ax.scatter(np.arange(len(d)),d,color='#168B88',s=18);ax.axhline(1,ls='--',color='#BE4C4D')
        ax.set(title=name,xlabel='Eligible parameter point',ylabel='PT/local ESS per second')
    fig.suptitle('Conservative point cost: charge the entire PT ladder to each target',fontsize=10)
    save(fig,'03_point_efficiency_full_ladder_cost')
    swaps=pd.read_csv(out/'swap_acceptance.csv')
    fig,ax=plt.subplots(figsize=(7,3))
    for g,d in swaps[swaps.phase=='initial'].groupby('g'):
        d=d.groupby(['T_low','T_high'])[['accepted','attempted']].sum().reset_index()
        ax.plot(np.sqrt(d.T_low*d.T_high),d.accepted/d.attempted,marker='.',lw=.8,label=f'g={g:g}')
    ax.set(xlabel='Geometric mean of adjacent temperatures',ylabel='Production swap acceptance',ylim=(-.02,1.02),title='Fixed ladder: bottlenecks remain visible')
    ax.legend(fontsize=6,ncol=3);save(fig,'04_swap_acceptance')
    trips=pd.read_csv(out/'roundtrips.csv')
    fig,ax=plt.subplots(figsize=(7,3))
    for phase,color,shift in [('initial','#168B88',-.08),('extension','#D6A343',.08)]:
        d=trips[trips.phase==phase].groupby(['g','repeat']).production_roundtrips.sum().reset_index()
        ax.scatter(d.g+shift/10,d.production_roundtrips,label=phase,color=color,s=24)
    ax.set(xlabel='Coupling g',ylabel='Completed cold-hot-cold trips (four ensembles)',title='Transport diagnostic; not a convergence certificate')
    ax.legend();save(fig,'05_roundtrips')
    return sorted(figdir.glob('*.png'))
