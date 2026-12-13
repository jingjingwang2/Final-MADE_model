"""Development-only MH comparison for a frozen conditional autoregressive model."""
from pathlib import Path
import json, time, hashlib, zipfile, io
import numpy as np
import pandas as pd
import torch
from numba import njit

OBSERVABLES = ['energy_per_spin', 'm', 'abs_m', 'mx', 'my', 'stripe_strength']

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


@torch.no_grad()
def current_log_q(network, states, g, temperature):
    x = torch.from_numpy(((states.reshape(len(states),-1).astype(np.float32)+1)/2).copy())
    c = torch.tensor([[g,temperature]],dtype=torch.float32).repeat(len(states),1)
    return network.log_prob(x,c).cpu().numpy().astype(np.float64)


@torch.no_grad()
def generate_pool(network_gpu, network_cpu, g, temperature, n, L, batch_size):
    device = next(network_gpu.parameters()).device
    spins, lqs = [], []
    max_error = 0.
    for left in range(0,n,batch_size):
        count = min(batch_size,n-left)
        c = torch.tensor([[g,temperature]],dtype=torch.float32,device=device).repeat(count,1)
        bits, sequential = network_gpu.sample(c)
        cpu_bits = bits.cpu()
        ccpu = c.cpu()
        evaluated = network_cpu.log_prob(cpu_bits,ccpu)
        err = float((evaluated-sequential.cpu()).abs().max())
        if not np.isfinite(err) or err > .01:
            raise RuntimeError(f'Proposal probability mismatch: {err}')
        max_error = max(max_error,err)
        spins.append((2*cpu_bits.numpy().astype(np.int8)-1).reshape(-1,L,L))
        lqs.append(evaluated.numpy().astype(np.float64))
        print(f'  Fresh proposals generated {left+count}/{n}',flush=True)
    return np.concatenate(spins), np.concatenate(lqs), max_error


def run_sampler(method, g, temperature, repeat, protocol, network_gpu, network_cpu):
    L, C = protocol['L'], protocol['chains']
    burn, keep, interval = protocol['burn_sweeps'], protocol['retained_sweeps'], protocol['global_interval']
    assert burn%interval == 0 and keep%interval == 0
    initial_seed = protocol['seed'] + repeat*10000 + int(round(g*100))*100 + int(round(temperature*100))
    initial = initial_states(L,C,initial_seed)
    states = initial.copy()
    # Independent transition RNG streams; initial states are matched and saved.
    method_offset = 100000000 if method=='hybrid' else 0
    run_seed = initial_seed + method_offset
    rng = np.random.default_rng(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(run_seed)
    traces = np.empty((C,keep//interval,6),dtype=np.float64)
    production_accept = np.zeros(C,dtype=np.int64)
    burn_accept = np.zeros(C,dtype=np.int64)
    n_blocks = (burn+keep)//interval
    if torch.cuda.is_available():torch.cuda.synchronize()
    start = time.perf_counter()
    generation_seconds = 0.
    max_probability_error = 0.
    if method=='hybrid':
        pstart = time.perf_counter()
        proposal_spins, proposal_logq, max_probability_error = generate_pool(
            network_gpu,network_cpu,g,temperature,n_blocks*C,L,protocol['proposal_batch'])
        if torch.cuda.is_available():torch.cuda.synchronize()
        generation_seconds = time.perf_counter()-pstart
    else:
        assert method=='local'
    for block in range(n_blocks):
        production = block*interval >= burn
        local_block(states,g,temperature,interval,int(rng.integers(1,2**31-1)),False,protocol['p_sym'])
        if method=='hybrid':
            begin = block*C
            proposals = proposal_spins[begin:begin+C]
            # Recompute current q after all local/symmetry moves, including rejections.
            lqx = current_log_q(network_cpu,states,g,temperature)
            ex = np.array([energy(s,g) for s in states])
            ey = np.array([energy(s,g) for s in proposals])
            log_alpha = -(ey-ex)/temperature + lqx - proposal_logq[begin:begin+C]
            accepted = np.log(rng.random(C)) < np.minimum(log_alpha,0.)
            states[accepted] = proposals[accepted]
            if production:production_accept += accepted
            else:burn_accept += accepted
        if production:
            index = block-burn//interval
            for chain in range(C):
                traces[chain,index] = measure(states[chain],g)
        if (block+1) % max(1,n_blocks//4)==0 or block+1==n_blocks:
            print(f'  {method} sweeps {min((block+1)*interval,burn+keep)}/{burn+keep}',flush=True)
    if torch.cuda.is_available():torch.cuda.synchronize()
    sampling_seconds = time.perf_counter()-start
    result = dict(method=method,g=g,T=temperature,repeat=repeat,seed=run_seed,
                  sampling_seconds=sampling_seconds,generation_seconds=generation_seconds,
                  production_accept_by_chain=production_accept.tolist(),burn_accept_by_chain=burn_accept.tolist(),
                  production_attempts=keep//interval*C if method=='hybrid' else 0,
                  burn_attempts=burn//interval*C if method=='hybrid' else 0,
                  max_probability_error=max_probability_error,
                  timing_scope='burn+production+generation+current_probability+measurement; excludes warmup/setup/analysis/saving',
                  fresh_proposals_consumed=n_blocks*C if method=='hybrid' else 0,
                  record_stride_sweeps=interval,retained_observations_per_chain=keep//interval)
    return traces, initial, states, result


def summarize_trace(traces, metadata):
    import arviz as az
    rows=[]
    for k,name in enumerate(OBSERVABLES):
        x=traces[:,:,k]
        constant = np.ptp(x)==0
        if constant:
            diagnostics = {key:float('nan') for key in ['rhat','bulk_ess','tail_ess','mean_ess','mcse']}
        else:
            diagnostics = dict(rhat=float(az.rhat(x,method='rank')),
                               bulk_ess=float(az.ess(x,method='bulk')),
                               tail_ess=float(az.ess(x,method='tail',prob=(.05,.95))),
                               mean_ess=float(az.ess(x,method='mean')),
                               mcse=float(az.mcse(x,method='mean')))
        finite = np.isfinite([diagnostics['rhat'],diagnostics['bulk_ess'],diagnostics['tail_ess']]).all()
        good = bool(finite and diagnostics['rhat']<=1.01 and diagnostics['bulk_ess']>=400 and diagnostics['tail_ess']>=400)
        rows.append({**{key:metadata[key] for key in ['g','T','repeat','method','sampling_seconds']},
                     'observable':name,'mean':float(x.mean()),'std':float(x.std()),**diagnostics,
                     'mean_ess_per_second':diagnostics['mean_ess']/metadata['sampling_seconds'],
                     'diagnostic_thresholds_met':good,'constant_trace':bool(constant)})
    return rows


def compare_methods(statistics):
    keys=['g','T','repeat','observable']
    local=statistics[statistics.method=='local']
    hybrid=statistics[statistics.method=='hybrid']
    paired=hybrid.merge(local,on=keys,suffixes=('_hybrid','_local'))
    paired['efficiency_ratio']=paired.mean_ess_per_second_hybrid/paired.mean_ess_per_second_local
    paired['combined_mcse']=np.sqrt(paired.mcse_hybrid**2+paired.mcse_local**2)
    paired['standardized_difference']=(paired.mean_hybrid-paired.mean_local)/paired.combined_mcse.replace(0,np.nan)
    paired['both_diagnostics_met']=paired.diagnostic_thresholds_met_hybrid & paired.diagnostic_thresholds_met_local
    return paired


def make_archive(out):
    target=out.with_suffix('.zip')
    temporary=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):
                z.write(p,str(p.relative_to(out)))
    temporary.replace(target)
    return target
