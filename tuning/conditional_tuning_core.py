"""Fixed-model development tuning; final-test conditions remain locked."""
from pathlib import Path
import io, json, time, hashlib, zipfile
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from numba import njit
OBSERVABLES = ['energy_per_spin', 'm', 'abs_m', 'mx', 'my', 'stripe_strength']

class ConditionalMADE(nn.Module):
    def __init__(self, n_sites=256, hidden=512):
        super().__init__()
        assert n_sites > 1
        self.n_sites, self.hidden = n_sites, hidden
        self.fc1 = nn.Linear(n_sites, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_sites)
        # Parameter information may enter every conditional; spin dependence stays masked.
        self.c1 = nn.Linear(3, hidden, bias=False)
        self.c2 = nn.Linear(3, hidden, bias=False)
        self.c3 = nn.Linear(3, n_sites, bias=False)
        inputs = torch.arange(1, n_sites + 1)
        degrees = torch.arange(hidden) % (n_sites - 1) + 1
        self.register_buffer('mask1', (inputs[None, :] <= degrees[:, None]).float())
        self.register_buffer('mask2', (degrees[None, :] <= degrees[:, None]).float())
        self.register_buffer('mask3', (degrees[None, :] < inputs[:, None]).float())
        self.register_buffer('context_mean', torch.zeros(3))
        self.register_buffer('context_scale', torch.ones(3))

    @staticmethod
    def features(c):
        g, temperature = c[:, 0], c[:, 1]
        return torch.stack((g, 1 / temperature, g / temperature), dim=1)

    @torch.no_grad()
    def fit_context_normalization(self, training_conditions):
        f = self.features(training_conditions)
        self.context_mean.copy_(f.mean(0))
        self.context_scale.copy_(f.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, x, conditions):
        c = (self.features(conditions) - self.context_mean) / self.context_scale
        h = torch.relu(F.linear(x, self.fc1.weight * self.mask1, self.fc1.bias) + self.c1(c))
        h = torch.relu(F.linear(h, self.fc2.weight * self.mask2, self.fc2.bias) + self.c2(c))
        logits = F.linear(h, self.fc3.weight * self.mask3, self.fc3.bias) + self.c3(c)
        # Identical bound in generation and probability evaluation, retaining nonzero support.
        return logits.clamp(-12, 12)

    def log_prob(self, x, conditions):
        return -F.binary_cross_entropy_with_logits(self(x, conditions), x, reduction='none').sum(1)

    @torch.no_grad()
    def sample(self, conditions):
        x = torch.zeros((len(conditions), self.n_sites), device=conditions.device)
        sequential_log_q = torch.zeros(len(x), device=x.device)
        for i in range(self.n_sites):
            logits = self(x, conditions)[:, i]
            x[:, i] = torch.bernoulli(torch.sigmoid(logits))
            sequential_log_q -= F.binary_cross_entropy_with_logits(logits, x[:, i], reduction='none')
        return x, sequential_log_q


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


def make_archive(out):
    target=out.with_suffix('.zip')
    temporary=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):
                z.write(p,str(p.relative_to(out)))
    temporary.replace(target)
    return target


class FrozenCachedMADE(nn.Module):
    """Same frozen weights and conditionals, with masked weights computed once."""
    def __init__(self, original):
        super().__init__()
        self.n_sites = original.n_sites
        for name, value in {
            'w1': original.fc1.weight*original.mask1, 'b1':original.fc1.bias,
            'w2': original.fc2.weight*original.mask2, 'b2':original.fc2.bias,
            'w3': original.fc3.weight*original.mask3, 'b3':original.fc3.bias,
            'cw1':original.c1.weight, 'cw2':original.c2.weight, 'cw3':original.c3.weight,
            'context_mean':original.context_mean, 'context_scale':original.context_scale}.items():
            self.register_buffer(name,value.detach().clone())

    def context(self,c):
        f=ConditionalMADE.features(c)
        return (f-self.context_mean)/self.context_scale

    def forward(self,x,c):
        c=self.context(c)
        h1=torch.relu(F.linear(x,self.w1,self.b1)+F.linear(c,self.cw1))
        h2=torch.relu(F.linear(h1,self.w2,self.b2)+F.linear(c,self.cw2))
        return (F.linear(h2,self.w3,self.b3)+F.linear(c,self.cw3)).clamp(-12,12)

    def log_prob(self,x,c):
        return -F.binary_cross_entropy_with_logits(self(x,c),x,reduction='none').sum(1)

    @torch.no_grad()
    def sample(self,c,return_logits=False):
        # Maintain the first-layer linear sum as sites are generated.
        # All dependencies, conditional features and output clipping are unchanged.
        b=len(c);c=self.context(c)
        pre1=self.b1[None,:]+F.linear(c,self.cw1)
        ctx2=F.linear(c,self.cw2);ctx3=F.linear(c,self.cw3)
        x=torch.zeros((b,self.n_sites),device=c.device)
        seq=torch.zeros(b,device=c.device)
        saved=[]
        for i in range(self.n_sites):
            h1=torch.relu(pre1)
            h2=torch.relu(F.linear(h1,self.w2,self.b2)+ctx2)
            logits=(F.linear(h2,self.w3[i:i+1],self.b3[i:i+1])[:,0]+ctx3[:,i]).clamp(-12,12)
            x[:,i]=torch.bernoulli(torch.sigmoid(logits))
            seq-=F.binary_cross_entropy_with_logits(logits,x[:,i],reduction='none')
            if return_logits:saved.append(logits)
            pre1=pre1+x[:,i:i+1]*self.w1[:,i][None,:]
        if return_logits:return x,seq,torch.stack(saved,1)
        return x,seq


def sync_device(model):
    device=next(model.buffers()).device if isinstance(model,FrozenCachedMADE) else next(model.parameters()).device
    if device.type=='cuda':torch.cuda.synchronize(device)


@torch.no_grad()
def verify_cached_models(plain,cached,conditions,atol=2e-4):
    device=next(plain.parameters()).device
    c=conditions.to(device)
    n=plain.n_sites
    x=torch.randint(2,(len(c),n),device=device).float()
    logits=plain(x,c);fast=cached(x,c)
    torch.testing.assert_close(logits,fast,atol=atol,rtol=1e-4)
    bits,seq,seq_logits=cached.sample(c,return_logits=True)
    original_logits=plain(bits,c)
    torch.testing.assert_close(seq_logits,original_logits,atol=atol,rtol=1e-4)
    probability_error=float((plain.log_prob(bits,c)-seq).abs().max())
    if probability_error>.002:raise RuntimeError(f'Cached sampling log probability mismatch: {probability_error}')
    return {'forward_max_absolute_error':float((logits-fast).abs().max()),
            'sequential_logits_max_absolute_error':float((seq_logits-original_logits).abs().max()),
            'sequential_log_q_max_absolute_error':probability_error,
            'all_conditionals_checked':n,'unchanged_frozen_weights':True}


@torch.no_grad()
def current_logq(network,states,g,T):
    x=torch.from_numpy(((states.reshape(len(states),-1).astype(np.float32)+1)/2).copy())
    c=torch.tensor([[g,T]],dtype=torch.float32).repeat(len(states),1)
    return network.log_prob(x,c).numpy().astype(np.float64)


@torch.no_grad()
def profiled_pool(generator,scorer,g,T,n,L,batch):
    device=next(generator.buffers()).device if isinstance(generator,FrozenCachedMADE) else next(generator.parameters()).device
    profile={k:0. for k in ['proposal_sampling_seconds','proposal_transfer_seconds','proposal_scoring_seconds','proposal_pool_other_seconds']}
    spin_batches=[];q_batches=[];maximum_error=0.
    sync_device(generator);pool_start=time.perf_counter()
    for left in range(0,n,batch):
        size=min(batch,n-left)
        c=torch.tensor([[g,T]],dtype=torch.float32,device=device).repeat(size,1)
        sync_device(generator);start=time.perf_counter()
        bits,seq=generator.sample(c)
        sync_device(generator);profile['proposal_sampling_seconds']+=time.perf_counter()-start
        start=time.perf_counter()
        xb,cb,sb=bits.cpu(),c.cpu(),seq.cpu()
        profile['proposal_transfer_seconds']+=time.perf_counter()-start
        start=time.perf_counter()
        q=scorer.log_prob(xb,cb)
        profile['proposal_scoring_seconds']+=time.perf_counter()-start
        err=float((q-sb).abs().max())
        if not np.isfinite(err) or err>.002:raise RuntimeError(f'GPU generation / CPU scoring log-q difference {err}')
        maximum_error=max(maximum_error,err)
        spin_batches.append((2*xb.numpy().astype(np.int8)-1).reshape(-1,L,L))
        q_batches.append(q.numpy().astype(np.float64))
        if left==0 or left+size==n or (left//batch+1)%4==0:
            print(f'  fresh proposals {left+size}/{n}',flush=True)
    spins=np.concatenate(spin_batches);lq=np.concatenate(q_batches)
    profile['proposal_pool_other_seconds']=max(0.,time.perf_counter()-pool_start-sum(profile.values()))
    return spins,lq,profile,maximum_error


def run_tuning_task(strategy,g,T,repeat,protocol,models):
    C,L=protocol['chains'],protocol['L']
    burn,keep=protocol['burn_sweeps'],protocol['retained_sweeps']
    stride=protocol['raw_record_stride'];interval=protocol['strategy_intervals'][strategy]
    assert burn%protocol['comparison_cycle']==0 and keep%protocol['comparison_cycle']==0
    if interval:assert interval%stride==0
    initial_seed=protocol['seed']+repeat*10000+int(round(g*100))*100+int(round(T*100))
    initial=initial_states(L,C,initial_seed);states=initial.copy()
    offset=protocol['strategy_seed_offsets'][strategy]
    run_seed=initial_seed+offset
    rng=np.random.default_rng(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(run_seed)
    traces=np.empty((C,keep//stride,6),dtype=np.float64)
    accepted_burn=np.zeros(C,dtype=np.int64);accepted_prod=np.zeros(C,dtype=np.int64)
    profile={k:0. for k in ['proposal_sampling_seconds','proposal_transfer_seconds','proposal_scoring_seconds',
                           'proposal_pool_other_seconds','current_scoring_seconds','local_update_seconds',
                           'mh_decision_seconds','measurement_seconds','python_other_seconds']}
    max_error=0.;cursor=0
    if torch.cuda.is_available():torch.cuda.synchronize()
    start_all=time.perf_counter()
    if interval:
        generator,scorer=models['plain'] if strategy=='plain10' else models['cached']
        n=((burn+keep)//interval)*C
        proposals,lqs,pool_profile,max_error=profiled_pool(generator,scorer,g,T,n,L,protocol['proposal_batch'])
        profile.update(pool_profile)
    blocks=(burn+keep)//stride
    for b in range(blocks):
        t=time.perf_counter()
        local_block(states,g,T,stride,int(rng.integers(1,2**31-1)),False,protocol['p_sym'])
        profile['local_update_seconds']+=time.perf_counter()-t
        completed=(b+1)*stride
        production=completed>burn
        if interval and completed%interval==0:
            t=time.perf_counter();lqx=current_logq(scorer,states,g,T)
            profile['current_scoring_seconds']+=time.perf_counter()-t
            t=time.perf_counter();y=proposals[cursor:cursor+C]
            ex=np.array([energy(s,g) for s in states]);ey=np.array([energy(s,g) for s in y])
            logalpha=-(ey-ex)/T+lqx-lqs[cursor:cursor+C]
            take=np.log(rng.random(C))<np.minimum(0.,logalpha)
            states[take]=y[take]
            if production:accepted_prod+=take
            else:accepted_burn+=take
            cursor+=C
            profile['mh_decision_seconds']+=time.perf_counter()-t
        if production:
            t=time.perf_counter();idx=(completed-burn)//stride-1
            for chain in range(C):traces[chain,idx]=measure(states[chain],g)
            profile['measurement_seconds']+=time.perf_counter()-t
        if (b+1)%max(1,blocks//4)==0 or b+1==blocks:
            print(f'  {strategy}: sweeps {completed}/{burn+keep}',flush=True)
    if interval:assert cursor==len(proposals)
    if torch.cuda.is_available():torch.cuda.synchronize()
    seconds=time.perf_counter()-start_all
    profile['python_other_seconds']=max(0.,seconds-sum(profile.values()))
    metadata=dict(g=g,T=T,repeat=repeat,method=strategy,strategy=strategy,seed=run_seed,
        initial_seed=initial_seed,sampling_seconds=seconds,profile=profile,
        production_accept_by_chain=accepted_prod.tolist(),burn_accept_by_chain=accepted_burn.tolist(),
        production_attempts=keep//interval*C if interval else 0,
        burn_attempts=burn//interval*C if interval else 0,
        fresh_proposals_consumed=cursor,max_probability_error=max_error,
        global_interval=interval,raw_record_stride_sweeps=stride,
        comparison_record_stride_sweeps=protocol['comparison_cycle'],
        timing_scope='burn+production+neural generation+transfer+scoring+local updates+measurements; excludes model/cache setup, warmup, analysis, saving',
        final_test_used=False)
    return traces,initial,states,metadata


def comparison_trace(raw,protocol):
    ratio=protocol['comparison_cycle']//protocol['raw_record_stride']
    assert protocol['comparison_cycle']%protocol['raw_record_stride']==0
    # Endpoints at 100,200,... retained sweeps. All update schedules repeat every 100 sweeps.
    return raw[:,ratio-1::ratio,:]


def summarise_tuning_runs(run_dir,protocol,protocol_sha):
    common=[];extended=[];metadata=[]
    for path in sorted(run_dir.glob('*.npz')):
        with np.load(path,allow_pickle=False) as d:
            m=json.loads(d['metadata'].item());raw=d['traces']
        assert m['protocol_sha256']==protocol_sha
        assert raw.shape==(protocol['chains'],protocol['retained_sweeps']//protocol['raw_record_stride'],6)
        assert np.isfinite(raw).all()
        metadata.append(m)
        common.extend(summarize_trace(comparison_trace(raw,protocol),m))
        if m['strategy'] in ('local','plain10','cached10'):
            extended.extend(summarize_trace(raw,m))
    return pd.DataFrame(common),pd.DataFrame(extended),metadata


def tune_comparisons(statistics):
    keys=['g','T','repeat','observable']
    baseline=statistics[statistics.method=='local']
    others=statistics[statistics.method!='local']
    paired=others.merge(baseline,on=keys,suffixes=('_candidate','_local'),validate='many_to_one')
    paired['efficiency_ratio']=paired.mean_ess_per_second_candidate/paired.mean_ess_per_second_local
    paired['combined_mcse']=np.sqrt(paired.mcse_candidate**2+paired.mcse_local**2)
    paired['standardized_difference']=(paired.mean_candidate-paired.mean_local)/paired.combined_mcse.replace(0,np.nan)
    paired['both_diagnostics_met']=paired.diagnostic_thresholds_met_candidate & paired.diagnostic_thresholds_met_local
    return paired
