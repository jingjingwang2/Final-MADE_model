"""Frozen final evaluation; no training or model selection on test results."""
from pathlib import Path
import io,json,time,hashlib,zipfile,copy
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from numba import njit
OBSERVABLES=['energy_per_spin','m','abs_m','mx','my','stripe_strength']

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


def neighbor_geometry(L):
    indices=[];masks=[]
    offsets=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    for site in range(L*L):
        r,c=divmod(site,L);ix=[];valid=[]
        for dr,dc in offsets:
            j=((r+dr)%L)*L+(c+dc)%L
            ix.append(j if j<site else 0);valid.append(float(j<site))
        indices.append(ix);masks.append(valid)
    return torch.tensor(indices,dtype=torch.long),torch.tensor(masks,dtype=torch.float32)


def residual_features(x,normalized_context,base_logits,index,mask):
    b,n=x.shape
    neighbors=(2*x[:,index.reshape(-1)].reshape(b,n,8)-1)*mask[None,:,:]
    return torch.cat((neighbors,mask[None,:,:].expand(b,-1,-1),
                      normalized_context[:,None,:].expand(-1,n,-1),base_logits[:,:,None]/6.),dim=2)


class LocalResidualMADE(nn.Module):
    def __init__(self,base,L=16,width=16):
        super().__init__()
        assert base.n_sites==L*L
        self.base=base;self.n_sites=base.n_sites;self.L=L;self.width=width
        index,mask=neighbor_geometry(L)
        self.register_buffer('neighbor_index',index)
        self.register_buffer('neighbor_mask',mask)
        self.local=nn.Sequential(nn.Linear(20,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))
        nn.init.zeros_(self.local[-1].weight);nn.init.zeros_(self.local[-1].bias)

    def forward(self,x,c):
        logits=self.base(x,c)
        context=(self.base.features(c)-self.base.context_mean)/self.base.context_scale
        features=residual_features(x,context,logits,self.neighbor_index,self.neighbor_mask)
        return (logits+self.local(features).squeeze(-1)).clamp(-12,12)

    def log_prob(self,x,c):
        return -F.binary_cross_entropy_with_logits(self(x,c),x,reduction='none').sum(1)


class CachedLocalResidual(nn.Module):
    def __init__(self,trained):
        super().__init__()
        self.base=FrozenCachedMADE(trained.base)
        self.local=copy.deepcopy(trained.local).eval()
        self.local.requires_grad_(False)
        self.register_buffer('neighbor_index',trained.neighbor_index.detach().clone())
        self.register_buffer('neighbor_mask',trained.neighbor_mask.detach().clone())
        self.n_sites=trained.n_sites

    def forward(self,x,c):
        logits=self.base(x,c)
        features=residual_features(x,self.base.context(c),logits,self.neighbor_index,self.neighbor_mask)
        return (logits+self.local(features).squeeze(-1)).clamp(-12,12)

    def log_prob(self,x,c):
        return -F.binary_cross_entropy_with_logits(self(x,c),x,reduction='none').sum(1)

    @torch.no_grad()
    def sample(self,c,return_logits=False):
        b=len(c);context=self.base.context(c)
        pre1=self.base.b1[None,:]+F.linear(context,self.base.cw1)
        ctx2=F.linear(context,self.base.cw2);ctx3=F.linear(context,self.base.cw3)
        x=torch.zeros((b,self.n_sites),device=c.device);seq=torch.zeros(b,device=c.device);saved=[]
        for i in range(self.n_sites):
            h1=torch.relu(pre1);h2=torch.relu(F.linear(h1,self.base.w2,self.base.b2)+ctx2)
            base_logit=(F.linear(h2,self.base.w3[i:i+1],self.base.b3[i:i+1])[:,0]+ctx3[:,i]).clamp(-12,12)
            neighbors=(2*x[:,self.neighbor_index[i]]-1)*self.neighbor_mask[i][None,:]
            features=torch.cat((neighbors,self.neighbor_mask[i][None,:].expand(b,-1),context,base_logit[:,None]/6.),dim=1)
            logit=(base_logit+self.local(features).squeeze(-1)).clamp(-12,12)
            x[:,i]=torch.bernoulli(torch.sigmoid(logit))
            seq-=F.binary_cross_entropy_with_logits(logit,x[:,i],reduction='none')
            if return_logits:saved.append(logit)
            pre1=pre1+x[:,i:i+1]*self.base.w1[:,i][None,:]
        if return_logits:return x,seq,torch.stack(saved,1)
        return x,seq


@torch.no_grad()
def check_residual(trained,device,all_sites=True):
    trained.eval();fast=CachedLocalResidual(trained).to(device).eval()
    x=torch.randint(2,(3,trained.n_sites),device=device).float()
    c=torch.tensor([[.3,1.2],[.5,1.2],[.7,1.2]],device=device)
    original=trained(x,c)
    sites=range(trained.n_sites) if all_sites else [0,1,trained.n_sites//2,trained.n_sites-1]
    for i in sites:
        changed=x.clone();changed[:,i:]=1-changed[:,i:]
        torch.testing.assert_close(trained(changed,c)[:,:i+1],original[:,:i+1],atol=1e-5,rtol=1e-5)
    bits,seq,logits=fast.sample(c,return_logits=True)
    direct=trained(bits,c)
    torch.testing.assert_close(logits,direct,atol=2e-4,rtol=1e-4)
    error=float((trained.log_prob(bits,c)-seq).abs().max())
    if not np.isfinite(error) or error>.002:raise RuntimeError(f'Cached residual probability error: {error}')
    return {'autoregressive_sites_checked':len(list(sites)),
            'sequential_logit_max_error':float((logits-direct).abs().max()),
            'sequential_log_q_max_error':error,'cached_probability_check_passed':True}


def initialize_residual(base_state,seed,device,config):
    torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    base=ConditionalMADE(config['n_sites'],config['base_hidden'])
    base.load_state_dict(base_state)
    return LocalResidualMADE(base,config['L'],config['local_width']).to(device)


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


def sync_device(model):
    device=next(model.buffers()).device if isinstance(model,FrozenCachedMADE) else next(model.parameters()).device
    if device.type=='cuda':torch.cuda.synchronize(device)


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


def final_sampler(label,g,T,repeat,protocol,models,retained_sweeps=None,phase='initial'):
    L,C=protocol['L'],protocol['chains']
    burn=protocol['burn_sweeps'];keep=retained_sweeps or protocol['retained_sweeps']
    stride=protocol['record_stride'];interval=protocol['global_interval']
    assert stride==interval and burn%stride==0 and keep%stride==0
    initial_seed=protocol['seed']+repeat*10000+int(round(g*100))*100+int(round(T*100))
    seed=initial_seed+protocol['method_seed_offsets'][label]+(1000000 if phase=='extension' else 0)
    initial=initial_states(L,C,initial_seed);states=initial.copy()
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    trace=np.empty((C,keep//stride,6),dtype=np.float64)
    accepted_burn=np.zeros(C,dtype=np.int64);accepted_prod=np.zeros(C,dtype=np.int64)
    cursor=0;maximum_error=0.
    profile={k:0. for k in ['proposal_sampling_seconds','proposal_transfer_seconds','proposal_scoring_seconds',
        'proposal_pool_other_seconds','current_scoring_seconds','local_update_seconds','mh_decision_seconds','measurement_seconds','python_other_seconds']}
    if torch.cuda.is_available():torch.cuda.synchronize()
    start=time.perf_counter()
    if label!='local':
        generator,scorer=models[label]
        proposals,logq_y,p,maximum_error=profiled_pool(generator,scorer,g,T,(burn+keep)//interval*C,L,protocol['proposal_batch'])
        profile.update(p)
    blocks=(burn+keep)//stride
    for b in range(blocks):
        t=time.perf_counter()
        local_block(states,g,T,stride,int(rng.integers(1,2**31-1)),False,protocol['p_sym'])
        profile['local_update_seconds']+=time.perf_counter()-t
        production=(b+1)*stride>burn
        if label!='local':
            t=time.perf_counter();logq_x=current_logq(scorer,states,g,T)
            profile['current_scoring_seconds']+=time.perf_counter()-t
            t=time.perf_counter();proposed=proposals[cursor:cursor+C]
            ex=np.array([energy(s,g) for s in states]);ey=np.array([energy(s,g) for s in proposed])
            log_alpha=-(ey-ex)/T+logq_x-logq_y[cursor:cursor+C]
            take=np.log(rng.random(C))<np.minimum(0.,log_alpha)
            states[take]=proposed[take]
            if production:accepted_prod+=take
            else:accepted_burn+=take
            cursor+=C
            profile['mh_decision_seconds']+=time.perf_counter()-t
        if production:
            t=time.perf_counter();index=b-burn//stride
            for chain in range(C):trace[chain,index]=measure(states[chain],g)
            profile['measurement_seconds']+=time.perf_counter()-t
        if (b+1)%max(1,blocks//4)==0 or b+1==blocks:
            print(f'  {label}: sweeps {(b+1)*stride}/{burn+keep}',flush=True)
    if label!='local':assert cursor==len(proposals)
    if torch.cuda.is_available():torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    profile['python_other_seconds']=max(0.,seconds-sum(profile.values()))
    metadata=dict(g=g,T=T,repeat=repeat,method=label,phase=phase,seed=seed,initial_seed=initial_seed,
        sampling_seconds=seconds,burn_sweeps=burn,retained_sweeps=keep,record_stride_sweeps=stride,
        production_accept_by_chain=accepted_prod.tolist(),burn_accept_by_chain=accepted_burn.tolist(),
        production_attempts=keep//interval*C if label!='local' else 0,
        burn_attempts=burn//interval*C if label!='local' else 0,
        fresh_proposals_consumed=cursor,max_probability_error=maximum_error,profile=profile,
        timing_scope='burn+production+generation+transfer+scoring+local+MH+measurement; excludes setup/warmup/analysis/saving',
        selected_training_seed=202,model_frozen_before_final_test=True)
    return trace,initial,states,metadata


def read_saved_runs(directory,protocol_sha):
    rows=[];metadata=[]
    for p in sorted(directory.glob('*.npz')):
        with np.load(p,allow_pickle=False) as saved:
            trace=saved['traces'];m=json.loads(saved['metadata'].item())
        assert m['protocol_sha256']==protocol_sha
        assert trace.shape==(4,m['retained_sweeps']//m['record_stride_sweeps'],6)
        assert np.isfinite(trace).all()
        rows.extend(summarize_trace(trace,m));metadata.append(m)
    return pd.DataFrame(rows),metadata


def extension_points(scan,protocol):
    # Decide only from predeclared convergence thresholds, never efficiency or model preference.
    primary=scan[scan.observable.isin(protocol['primary_observables'])]
    failures=primary[~primary.diagnostic_thresholds_met]
    risk=[]
    for (g,T),d in failures.groupby(['g','T']):
        rh=d.rhat.fillna(np.inf)
        ess=d.bulk_ess.fillna(0.)
        risk.append(dict(g=float(g),T=float(T),flagged_rows=len(d),max_rhat=float(rh.max()),min_bulk=float(ess.min())))
    risk.sort(key=lambda r:(-r['flagged_rows'],-r['max_rhat'],r['min_bulk'],r['g'],r['T']))
    chosen=risk[:protocol['max_extension_points']]
    return chosen,risk


def pair_final(statistics):
    keys=['g','T','repeat','observable']
    local=statistics[statistics.method=='local']
    learned=statistics[statistics.method!='local']
    paired=learned.merge(local,on=keys,suffixes=('_learned','_local'),validate='many_to_one')
    paired['efficiency_ratio_vs_local']=paired.mean_ess_per_second_learned/paired.mean_ess_per_second_local
    paired['combined_mcse']=np.sqrt(paired.mcse_learned**2+paired.mcse_local**2)
    paired['standardized_difference']=(paired.mean_learned-paired.mean_local)/paired.combined_mcse.replace(0,np.nan)
    paired['both_diagnostics_met']=paired.diagnostic_thresholds_met_learned & paired.diagnostic_thresholds_met_local
    old=statistics[statistics.method=='old_conditional']
    new=statistics[statistics.method=='refined_202']
    comparison=new.merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
    comparison['new_over_old_efficiency_ratio']=comparison.mean_ess_per_second_new/comparison.mean_ess_per_second_old
    comparison['both_diagnostics_met']=comparison.diagnostic_thresholds_met_new & comparison.diagnostic_thresholds_met_old
    return paired,comparison


@torch.no_grad()
def final_density_evaluation(data_path,plan,density_models,device):
    rows=[];references=[]
    with zipfile.ZipFile(data_path) as archive:
        names=archive.namelist()
        for pid,row in plan.iterrows():
            choices=[n for n in names if Path(n).name==Path(row.source).name]
            name=row.source if row.source in names else choices[0] if len(choices)==1 else None
            if name is None:raise ValueError('Missing/ambiguous source '+row.source)
            raw=archive.read(name)
            if hashlib.sha256(raw).hexdigest()!=row.sha256:raise ValueError('Changed source '+row.source)
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                labels=data['split'].astype(str);ix=np.flatnonzero(labels=='test')
                # Chronological order within the original held-out chain is retained.
                ix=ix[np.argsort(data['sweep'][ix],kind='stable')]
                spins=data['configurations'][ix]
                bits=(spins.reshape(-1,256).astype(np.float32)+1)/2
                assert len(bits)==int(row.n_test)
            x=torch.from_numpy(bits).to(device)
            c=torch.tensor([[float(row.g),float(row['T'])]],dtype=torch.float32,device=device).repeat(len(x),1)
            for label,model in density_models.items():
                nll=float((-model.log_prob(x,c)/256).mean())
                rows.append(dict(point_id=int(pid),g=float(row.g),T=float(row['T']),point_role=row.point_role,
                    historical_point=bool(row.legacy_point),model=label,test_nll_per_spin=nll,test_samples=len(x)))
            vals=np.array([measure(s,float(row.g)) for s in spins])
            for k,observable in enumerate(OBSERVABLES):
                references.append(dict(point_id=int(pid),g=float(row.g),T=float(row['T']),point_role=row.point_role,
                    observable=observable,test_reference_mean=float(vals[:,k].mean()),
                    test_reference_std=float(vals[:,k].std()),test_reference_samples=len(spins),
                    reference_is_exact=False,reference_is_independent_iid=False))
            if (pid+1)%10==0 or pid+1==len(plan):print(f'Frozen density evaluation {pid+1}/{len(plan)} points',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(references)
