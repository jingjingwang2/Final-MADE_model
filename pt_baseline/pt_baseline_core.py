"""Supplementary CPU parallel-tempering baseline. No model training or selection."""
from pathlib import Path
import io,json,time,hashlib,zipfile,platform,sys,os
import numpy as np
import pandas as pd
from numba import njit
OBSERVABLES=['energy_per_spin','m','abs_m','mx','my','stripe_strength']
@njit
def energy(spins, g):
    L = spins.shape[0]
    result = 0.
    for i in range(L):
        for j in range(L):
            s = int(spins[i,j])
            result -= s * (int(spins[(i+1)%L,j]) + int(spins[i,(j+1)%L]))
            result += g * s * (int(spins[(i+1)%L,(j+1)%L]) + int(spins[(i+1)%L,(j-1)%L]))
    return result

@njit
def delta_energy(spins, i, j, g):
    L = spins.shape[0]
    nearest = int(spins[(i+1)%L,j]) + int(spins[(i-1)%L,j]) + int(spins[i,(j+1)%L]) + int(spins[i,(j-1)%L])
    diagonal = int(spins[(i+1)%L,(j+1)%L]) + int(spins[(i+1)%L,(j-1)%L]) + int(spins[(i-1)%L,(j+1)%L]) + int(spins[(i-1)%L,(j-1)%L])
    return 2 * int(spins[i,j]) * (nearest - g * diagonal)

@njit
def measure(spins, g):
    L = spins.shape[0]
    m, mx, my = 0., 0., 0.
    for i in range(L):
        for j in range(L):
            s = int(spins[i,j])
            m += s
            mx += s * (1 if j%2 == 0 else -1)
            my += s * (1 if i%2 == 0 else -1)
    m /= L*L; mx /= L*L; my /= L*L
    return np.array([energy(spins,g)/(L*L),m,abs(m),mx,my,mx*mx+my*my])

@njit
def local_block(states, g, temperature, sweeps, seed, record=True, p_sym=.2):
    # Random-site Metropolis, with the same symmetry updates in both methods.
    np.random.seed(seed)
    C, L, _ = states.shape
    traces = np.empty((C, sweeps if record else 0, 6))
    for t in range(sweeps):
        for c in range(C):
            for _ in range(L*L):
                i, j = np.random.randint(L), np.random.randint(L)
                d = delta_energy(states[c],i,j,g)
                if d <= 0 or np.random.random() < np.exp(-d/temperature):
                    states[c,i,j] *= -1
            if np.random.random() < p_sym:
                states[c] *= -1
            if np.random.random() < p_sym:
                states[c] = states[c].T.copy()
            if record:
                traces[c,t] = measure(states[c],g)
    return traces

def initial_states(L, chains, seed):
    assert chains == 4
    rng = np.random.default_rng(seed)
    states = np.ones((chains,L,L),dtype=np.int8)
    states[1] = (1-2*(np.arange(L)%2))[None,:]
    states[2] = (1-2*(np.arange(L)%2))[:,None]
    states[3] = rng.choice(np.array([-1,1],dtype=np.int8),size=(L,L))
    return states

def summarize_trace(traces, metadata):
    import arviz as az
    rows=[]
    for k,name in enumerate(OBSERVABLES):
        x=traces[:,:,k]
        constant = np.ptp(x)==0
        if constant:
            diagnostics = {key:float('nan') for key in ['rhat','bulk_ess','tail_ess','mean_ess','mcse']}
        else:
            diagnostics = dict(rhat=float(np.asarray(az.rhat(x,method='rank')).item()),
                               bulk_ess=float(np.asarray(az.ess(x,method='bulk')).item()),
                               tail_ess=float(np.asarray(az.ess(x,method='tail',prob=(.05,.95))).item()),
                               mean_ess=float(np.asarray(az.ess(x,method='mean')).item()),
                               mcse=float(np.asarray(az.mcse(x,method='mean')).item()))
        finite = np.isfinite([diagnostics['rhat'],diagnostics['bulk_ess'],diagnostics['tail_ess']]).all()
        good = bool(finite and diagnostics['rhat']<=1.01 and diagnostics['bulk_ess']>=400 and diagnostics['tail_ess']>=400)
        rows.append({**{key:metadata[key] for key in ['g','T','repeat','method','sampling_seconds']},
                     'observable':name,'mean':float(x.mean()),'std':float(x.std()),**diagnostics,
                     'mean_ess_per_second':diagnostics['mean_ess']/metadata['sampling_seconds'],
                     'diagnostic_thresholds_met':good,'constant_trace':bool(constant)})
    return rows

PRIMARY=['energy_per_spin','abs_m','stripe_strength']

def temperature_ladder(targets):
    """Fixed geometric support; include exact targets, never tune using results."""
    support=np.geomspace(.5,6.,int(np.ceil(np.log(12.)/np.log(1.08)))+1)
    values=list(map(float,targets))
    for t in support:
        if not any(abs(t-x)<1e-10 for x in values):values.append(float(t))
    return np.array(sorted(values),dtype=np.float64)

@njit
def pt_block(states,energies,walker_ids,temperatures,g,sweeps,seed,p_sym,stride,
             swap_interval,start_sweep,accepted,attempted,trip_stage,roundtrips):
    """Four independent extended ensembles; measurements follow temperature slots."""
    np.random.seed(seed)
    C,R,L,_=states.shape
    count=(start_sweep+sweeps)//stride-start_sweep//stride
    traces=np.empty((R,C,count,6),dtype=np.float64)
    cursor=0
    for step in range(sweeps):
        t=start_sweep+step+1
        for c in range(C):
            for r in range(R):
                for _ in range(L*L):
                    i,j=np.random.randint(L),np.random.randint(L)
                    d=delta_energy(states[c,r],i,j,g)
                    if d<=0 or np.random.random()<np.exp(-d/temperatures[r]):
                        states[c,r,i,j]*=-1;energies[c,r]+=d
                if np.random.random()<p_sym:states[c,r]*=-1
                if np.random.random()<p_sym:states[c,r]=states[c,r].T.copy()
        if t%swap_interval==0:
            # Alternating disjoint pairs: the full schedule preserves the product target.
            parity=(t//swap_interval-1)%2
            for c in range(C):
                for r in range(parity,R-1,2):
                    loga=(1./temperatures[r]-1./temperatures[r+1])*(energies[c,r]-energies[c,r+1])
                    attempted[c,r]+=1
                    if np.log(max(np.random.random(),1e-300))<min(0.,loga):
                        tmp=states[c,r].copy();states[c,r]=states[c,r+1];states[c,r+1]=tmp
                        e=energies[c,r];energies[c,r]=energies[c,r+1];energies[c,r+1]=e
                        ident=walker_ids[c,r];walker_ids[c,r]=walker_ids[c,r+1];walker_ids[c,r+1]=ident
                        accepted[c,r]+=1
                cold=walker_ids[c,0];hot=walker_ids[c,R-1]
                if trip_stage[c,cold]==2:roundtrips[c,cold]+=1
                trip_stage[c,cold]=1
                if trip_stage[c,hot]==1:trip_stage[c,hot]=2
        if t%stride==0:
            for c in range(C):
                for r in range(R):traces[r,c,cursor]=measure(states[c,r],g)
            cursor+=1
    return traces

def pt_initial(g,repeat,temperatures,protocol):
    C,L=protocol['chains'],protocol['L'];R=len(temperatures)
    result=np.empty((C,R,L,L),dtype=np.int8)
    for r,T in enumerate(temperatures):
        seed=protocol['original_seed']+repeat*10000+int(round(g*100))*100+int(round(T*100))
        result[:,r]=initial_states(L,C,seed)
    return result

def sample_pt(g,repeat,targets,keep,phase,protocol):
    ts=temperature_ladder(targets);C=protocol['chains'];R=len(ts)
    initial=pt_initial(g,repeat,ts,protocol);states=initial.copy()
    energies=np.array([[energy(s,g) for s in ensemble] for ensemble in states])
    ids=np.tile(np.arange(R),(C,1));stage=np.zeros((C,R),dtype=np.int64)
    stage[:,0]=1;trips=np.zeros((C,R),dtype=np.int64)
    acc=np.zeros((C,R-1),dtype=np.int64);att=acc.copy()
    burn_acc=acc.copy();burn_att=acc.copy();burn_trips=trips.copy()
    seed=protocol['seed']+repeat*10000+int(round(g*100))*100+(1000000 if phase=='extension' else 0)
    rng=np.random.default_rng(seed);chunks=[];burn=protocol['burn_sweeps'];stride=protocol['record_stride']
    drift=0.;start=time.perf_counter();sweep=0;chunk_number=0
    for production,length in [(False,burn),(True,keep)]:
        if production:
            burn_acc=acc.copy();burn_att=att.copy();burn_trips=trips.copy()
            acc[:]=0;att[:]=0;trips[:]=0;stage[:]=0
            for c in range(C):stage[c,ids[c,0]]=1
        for left in range(0,length,protocol['chunk_sweeps']):
            n=min(protocol['chunk_sweeps'],length-left)
            block=pt_block(states,energies,ids,ts,g,n,int(rng.integers(1,2**31-1)),
                protocol['p_sym'],stride,protocol['swap_interval'],sweep,acc,att,stage,trips)
            sweep+=n;chunk_number+=1
            # Verify cached energies, then eliminate accumulated floating-point roundoff.
            exact=np.array([[energy(s,g) for s in ensemble] for ensemble in states])
            drift=max(drift,float(np.abs(exact-energies).max()))
            if not np.allclose(exact,energies,rtol=0,atol=1e-6):raise RuntimeError('PT cached-energy mismatch')
            energies[:]=exact
            if production:chunks.append(block)
            if chunk_number%5==0 or left+n==length:
                print(f'  PT g={g:g}, repeat={repeat+1}, {phase}: {sweep}/{burn+keep} sweeps',flush=True)
    trace=np.concatenate(chunks,axis=2)
    seconds=time.perf_counter()-start
    meta=dict(g=float(g),repeat=repeat,method='parallel_tempering',phase=phase,seed=seed,
        sampling_seconds=seconds,burn_sweeps=burn,retained_sweeps=keep,
        record_stride_sweeps=stride,temperatures=ts.tolist(),target_temperatures=list(map(float,targets)),
        replicas_per_ensemble=R,independent_ensembles=C,swap_interval=protocol['swap_interval'],
        production_swap_accepted=acc.tolist(),production_swap_attempted=att.tolist(),
        burn_swap_accepted=burn_acc.tolist(),burn_swap_attempted=burn_att.tolist(),
        production_roundtrips=trips.tolist(),burn_roundtrips=burn_trips.tolist(),
        maximum_cached_energy_error=drift,
        timing_scope='full ladder, all four independent ensembles, burn+production+swaps+measurement+energy checks; excludes JIT/setup/diagnostics/saving',
        single_point_cost='full ladder wall time; no division by replica count',
        portfolio_cost='one full ladder wall time per g/repeat/phase, shared only over prespecified requested target temperatures')
    return trace,initial,states,meta

def sample_local(g,T,repeat,keep,phase,protocol):
    initial_seed=protocol['original_seed']+repeat*10000+int(round(g*100))*100+int(round(T*100))
    seed=initial_seed+(1000000 if phase=='extension' else 0)
    initial=initial_states(protocol['L'],protocol['chains'],initial_seed);states=initial.copy()
    rng=np.random.default_rng(seed);stride=protocol['record_stride'];burn=protocol['burn_sweeps']
    trace=np.empty((protocol['chains'],keep//stride,6));start=time.perf_counter()
    for b in range((burn+keep)//stride):
        local_block(states,g,T,stride,int(rng.integers(1,2**31-1)),False,protocol['p_sym'])
        if (b+1)*stride>burn:
            for c in range(protocol['chains']):trace[c,b-burn//stride]=measure(states[c],g)
    seconds=time.perf_counter()-start
    return trace,initial,states,dict(g=float(g),T=float(T),repeat=repeat,method='local_rerun',phase=phase,
        seed=seed,initial_seed=initial_seed,sampling_seconds=seconds,burn_sweeps=burn,retained_sweeps=keep,
        record_stride_sweeps=stride,timing_scope='same original local kernel; burn+production+symmetry+measurement; excludes JIT/setup/diagnostics/saving')

def warmup(protocol):
    p=dict(protocol,L=4,burn_sweeps=100,chunk_sweeps=100)
    sample_local(.3,1.6,0,100,'warmup',p)
    sample_pt(.3,0,[.7,1.6],100,'warmup',p)

def load_input(path):
    raw=Path(path).read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        if 'data/final_results.zip' in outer.namelist():raw=outer.read('data/final_results.zip')
    z=zipfile.ZipFile(io.BytesIO(raw));z.testzip()
    required=['protocol.json','frozen_parameter_split.csv','final_sampling_statistics.csv','extension_decision.json']
    for name in required:
        if name not in z.namelist():raise ValueError('Not the final result ZIP: missing '+name)
    return z,hashlib.sha256(raw).hexdigest()

def summarize_jobs(out,jobs,protocol_sha):
    rows=[];swaps=[];roundtrips=[];costs=[]
    for job in jobs:
        path=out/'runs'/job['filename']
        if not path.exists():continue
        with np.load(path,allow_pickle=False) as d:
            trace=d['traces'];m=json.loads(d['metadata'].item())
            assert m['protocol_sha256']==protocol_sha
            costs.append({k:m[k] for k in ['g','repeat','method','phase','sampling_seconds','retained_sweeps']})
            if m['method']=='parallel_tempering':
                ts=np.array(m['temperatures'])
                for T in m['target_temperatures']:
                    r=int(np.argmin(abs(ts-T)));assert abs(ts[r]-T)<1e-10
                    rows.extend(dict(row,phase=m['phase'],retained_sweeps=m['retained_sweeps'])
                        for row in summarize_trace(trace[r],dict(m,T=T)))
                for c,(a,n) in enumerate(zip(m['production_swap_accepted'],m['production_swap_attempted'])):
                    for r in range(len(ts)-1):
                        swaps.append(dict(g=m['g'],repeat=m['repeat'],phase=m['phase'],ensemble=c,
                            T_low=ts[r],T_high=ts[r+1],accepted=a[r],attempted=n[r],
                            acceptance=a[r]/n[r] if n[r] else float('nan')))
                for c,counts in enumerate(m['production_roundtrips']):
                    roundtrips.append(dict(g=m['g'],repeat=m['repeat'],phase=m['phase'],ensemble=c,
                        production_roundtrips=sum(counts),walkers_completing_roundtrip=sum(x>0 for x in counts)))
            else:rows.extend(dict(row,phase=m['phase'],retained_sweeps=m['retained_sweeps'])
                for row in summarize_trace(trace,m))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'all_sampling_statistics.csv',index=False)
    pd.DataFrame(swaps).to_csv(out/'swap_acceptance.csv',index=False)
    pd.DataFrame(roundtrips).to_csv(out/'roundtrips.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'job_costs.csv',index=False)
    return frame

def select_final(frame,extended):
    flags=np.array([(float(g),float(T)) in extended for g,T in zip(frame.g,frame['T'])])
    return frame[((~flags)&(frame.phase=='initial'))|(flags&(frame.phase=='extension'))].copy()

def analyze(out,jobs,protocol,protocol_sha,original):
    allstats=summarize_jobs(out,jobs,protocol_sha)
    done=sum((out/'runs'/j['filename']).exists() for j in jobs)
    if done!=len(jobs):
        return dict(complete=False,jobs_completed=done,jobs_total=len(jobs))
    extended={tuple(x) for x in protocol['extended_points']}
    final=select_final(allstats,extended);final.to_csv(out/'final_sampling_statistics.csv',index=False)
    p=final[final.observable.isin(PRIMARY)]
    coverage=p.groupby(['g','T','method']).diagnostic_thresholds_met.all().unstack('method')
    coverage.to_csv(out/'primary_diagnostic_coverage.csv')
    keys=['g','T','repeat','observable']
    paired=final[final.method=='parallel_tempering'].merge(final[final.method=='local_rerun'],on=keys,suffixes=('_pt','_local'))
    paired['ESS_per_second_ratio_pt_to_local']=paired.mean_ess_per_second_pt/paired.mean_ess_per_second_local
    paired['standardized_mean_difference']=(paired.mean_pt-paired.mean_local)/np.sqrt(paired.mcse_pt**2+paired.mcse_local**2)
    eligible=set(coverage.index[coverage.all(axis=1)].tolist())
    paired['all_primary_all_repeats_both_methods_pass']=[(g,T) in eligible for g,T in zip(paired.g,paired['T'])]
    paired.to_csv(out/'pt_vs_local_same_environment.csv',index=False)
    # Published ML times are never treated as current-host measurements.
    ref=original[original.method=='refined_202'].copy()
    comparison=final[final.method=='parallel_tempering'].merge(ref,on=keys,suffixes=('_pt','_archived_ml'))
    comparison['standardized_mean_difference']=(comparison.mean_pt-comparison.mean_archived_ml)/np.sqrt(comparison.mcse_pt**2+comparison.mcse_archived_ml**2)
    comparison['archived_timing_comparable']=False
    # Remove old timing/efficiency fields to prevent accidental cross-hardware speed claims.
    comparison=comparison.drop(columns=[c for c in comparison if c.endswith('_archived_ml') and ('second' in c)])
    comparison.to_csv(out/'pt_vs_archived_ml_physics_only.csv',index=False)
    # Portfolio accounting uses INITIAL runs only: same budget, no duplicate ladder costs.
    # Include a g family only when ALL its requested temperatures pass for BOTH methods.
    ini=allstats[(allstats.phase=='initial')&allstats.observable.isin(PRIMARY)]
    pass_by_g=ini.groupby('g').diagnostic_thresholds_met.all()
    eligible_g=set(pass_by_g[pass_by_g].index.tolist())
    costs=pd.read_csv(out/'job_costs.csv');portfolio=[]
    for repeat in range(protocol['repeats']):
        for obs in PRIMARY:
            for method in ['local_rerun','parallel_tempering']:
                d=ini[(ini['repeat']==repeat)&(ini.observable==obs)&(ini.method==method)&ini.g.isin(eligible_g)]
                c=costs[(costs['repeat']==repeat)&(costs.method==method)&(costs.phase=='initial')&costs.g.isin(eligible_g)]
                sec=float(c.sampling_seconds.sum())
                portfolio.append(dict(repeat=repeat,observable=obs,method=method,
                    eligible_g_count=len(eligible_g),target_points=len(d),sum_marginal_mean_ess=float(d.mean_ess.sum()),
                    full_sampling_seconds=sec,sum_marginal_ess_per_second=float(d.mean_ess.sum()/sec) if sec else float('nan'),
                    interpretation='sum of marginal temperature-specific ESS; not ESS for a pooled independent sample'))
    pd.DataFrame(portfolio).to_csv(out/'initial_temperature_portfolio_efficiency.csv',index=False)
    # Explicit tau derived from mean ESS, measured in recorded-observation units.
    final['tau_int_mean_ess_observation_units']=protocol['chains']*(final.retained_sweeps/protocol['record_stride'])/(2*final.mean_ess)
    final['tau_int_mean_ess_sweeps']=final.tau_int_mean_ess_observation_units*protocol['record_stride']
    final.to_csv(out/'final_statistics_with_ESS_implied_tau.csv',index=False)
    result=dict(complete=True,supplementary_after_original_final_evaluation=True,original_results_preserved=True,
        jobs_completed=done,jobs_total=len(jobs),points=int(len(coverage)),
        pt_primary_all_repeats_pass_points=int(coverage.parallel_tempering.sum()),
        local_primary_all_repeats_pass_points=int(coverage.local_rerun.sum()),
        same_environment_fully_comparable_points=len(eligible),
        initial_portfolio_eligible_g=sorted(eligible_g),archived_ml_timing_comparable=False,
        no_new_model_selection=True,temperature_ladder_adapted=False)
    (out/'completion_status.json').write_text(json.dumps(result,indent=2))
    return result

def make_archive(out):
    target=out.with_suffix('.zip');temp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):z.write(p,str(p.relative_to(out)))
    temp.replace(target);return target

def run_jobs(out,jobs,protocol,protocol_sha):
    (out/'runs').mkdir(exist_ok=True)
    for index,j in enumerate(jobs):
        target=out/'runs'/j['filename']
        if target.exists():
            with np.load(target,allow_pickle=False) as saved:
                m=json.loads(saved['metadata'].item());assert m['protocol_sha256']==protocol_sha
            print(f'Reuse {index+1}/{len(jobs)}: {j["filename"]}',flush=True);continue
        print(f'Job {index+1}/{len(jobs)}: {j["filename"]}',flush=True)
        if j['method']=='parallel_tempering':
            trace,initial,states,meta=sample_pt(j['g'],j['repeat'],j['targets'],j['keep'],j['phase'],protocol)
        else:trace,initial,states,meta=sample_local(j['g'],j['T'],j['repeat'],j['keep'],j['phase'],protocol)
        meta['protocol_sha256']=protocol_sha
        temp=target.with_suffix('.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,traces=trace,initial=initial,final=states,metadata=np.array(json.dumps(meta)))
        temp.replace(target)
        print(f'  Saved ({meta["sampling_seconds"]:.2f}s sampling).',flush=True)
        if (index+1)%12==0:print('Partial backup:',make_archive(out),flush=True)

def prepare(path,output_root,implementation_sha):
    import numba,arviz
    source,source_sha=load_input(path)
    if source_sha!='ed959734754b84bfccb1710958894b7494b6174e94451aba4fc731171924bfbd':
        source.close()
        raise ValueError('Input differs from the frozen final result ZIP. Use final_24f42b5beadb_e94d8c68.zip or the provided final package.')
    old=json.loads(source.read('protocol.json'))
    plan=pd.read_csv(io.BytesIO(source.read('frozen_parameter_split.csv')))
    test=plan[plan.point_role.str.startswith('test_')].sort_values(['g','T'])
    decision=json.loads(source.read('extension_decision.json'))
    extended=sorted((float(x['g']),float(x['T'])) for x in decision['selected_points'])
    protocol=dict(version='07-PT-v1',L=old['L'],chains=old['chains'],repeats=old['repeats'],
        burn_sweeps=old['burn_sweeps'],retained_sweeps=old['retained_sweeps'],record_stride=old['record_stride'],
        p_sym=old['p_sym'],swap_interval=10,chunk_sweeps=1000,seed=20261203,original_seed=old['seed'],
        ladder_rule='union of exact final target T and geometric .5..6 with adjacent ratio <=1.08; no adaptation',
        extension_rule='repeat exactly original frozen extension points/budgets; no new diagnostic-dependent extensions',
        extended_points=extended,extension_retained_sweeps=old['extension_retained_sweeps'],
        source_sha256=source_sha,implementation_sha256=implementation_sha,
        supplementary_after_original_final_evaluation=True,archived_ml_timings_comparable=False,
        primary_observables=PRIMARY,diagnostics=dict(rank_rhat_max=1.01,bulk_ess_min=400,tail_ess_min=400))
    assert len(test)==27 and old['L']==16 and old['chains']==4 and old['repeats']==3
    groups={float(g):list(map(float,d['T'])) for g,d in test.groupby('g')}
    protocol['targets_by_g']={str(g):ts for g,ts in groups.items()}
    protocol['ladders_by_g']={str(g):temperature_ladder(ts).tolist() for g,ts in groups.items()}
    protocol_sha=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),cpu)
    environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        numba=numba.__version__,arviz=arviz.__version__,cpu=cpu,machine=platform.machine(),
        platform=platform.platform(),host=platform.node(),threads='serial numba kernels, four ensembles executed sequentially',
        timing_batch='new local and PT are run in the same session')
    env_sha=hashlib.sha256(json.dumps(environment,sort_keys=True).encode()).hexdigest()
    out=Path(output_root)/('pt_baseline_'+protocol_sha[:12]+'_'+env_sha[:8]);out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True))
    (out/'environment.json').write_text(json.dumps(environment,indent=2,sort_keys=True))
    for name in ['frozen_parameter_split.csv','protocol.json','extension_decision.json','final_sampling_statistics.csv','environment.json']:
        (out/('original_'+name)).write_bytes(source.read(name))
    original=pd.read_csv(io.BytesIO(source.read('final_sampling_statistics.csv')))
    jobs=[]
    for phase in ['initial','extension']:
        for g,targets in groups.items():
            needed=targets if phase=='initial' else [T for T in targets if (g,T) in extended]
            if not needed:continue
            keep=protocol['retained_sweeps'] if phase=='initial' else protocol['extension_retained_sweeps']
            for repeat in range(protocol['repeats']):
                local=[dict(g=g,T=T,repeat=repeat,method='local_rerun',phase=phase,keep=keep,
                    filename=f'{phase}_g{g:.2f}_T{T:.2f}_local_repeat{repeat+1}.npz') for T in needed]
                # Alternate order by repeat to reduce a simple thermal/time-order bias.
                pt=dict(g=g,targets=needed,ladder_targets=targets,repeat=repeat,method='parallel_tempering',phase=phase,
                    keep=keep,filename=f'{phase}_g{g:.2f}_PT_repeat{repeat+1}.npz')
                # Extension uses the SAME ladder as the initial run; restrict only recorded target analysis.
                pt['targets']=targets
                jobs.extend(local+[pt] if repeat%2==0 else [pt]+local)
    (out/'job_plan.json').write_text(json.dumps(jobs,indent=2))
    source.close()
    return out,protocol,protocol_sha,jobs,original
