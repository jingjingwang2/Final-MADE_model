"""One bounded local-residual refinement, validation data only."""
from pathlib import Path
import io,json,time,hashlib,zipfile,copy
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_plan(plan_csv, status):
    assert status['ready_for_conditional_training'] is True
    assert hashlib.sha256(plan_csv.encode()).hexdigest() == status['split_sha256']
    plan = pd.read_csv(io.StringIO(plan_csv))
    assert len(plan) == status['unique_points'] == 120
    assert not plan.duplicated(['L', 'g', 'T']).any()
    assert set(plan.point_role) == {'train_point', 'validation_unseen_T', 'test_unseen_T', 'test_unseen_g'}
    assert (plan.loc[plan.point_role != 'train_point', 'optimization_samples'] == 0).all()
    assert not plan.loc[plan.point_role == 'train_point', 'g'].eq(.55).any()
    return plan


def load_training_data(path, plan):
    """Verify all source bytes; only unpack training/validation parameter points."""
    archive = zipfile.ZipFile(path) if path.is_file() else None
    names = archive.namelist() if archive else [str(p.relative_to(path)) for p in path.rglob('ising_L*.npz')]
    by_base = {}
    for name in names:
        if name.endswith('.npz'):
            by_base.setdefault(Path(name).name, []).append(name)
    xs, cs, vs, vc, vp = [], [], [], [], []
    consumed = []
    for pid, row in plan.iterrows():
        candidates = by_base.get(Path(row.source).name, [])
        if row.source in names:
            chosen = row.source
        elif len(candidates) == 1:
            chosen = candidates[0]
        else:
            raise ValueError(f'Missing or ambiguous file: {row.source}')
        raw = archive.read(chosen) if archive else (path / chosen).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.sha256:
            raise ValueError(f'Source hash differs from frozen inventory: {chosen}')
        if row.point_role in ('train_point', 'validation_unseen_T'):
            with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                assert int(d['L']) == 16 and np.isclose(float(d['g']), row.g) and np.isclose(float(d['T']), row['T'])
                labels = d['split'].astype(str)
                spins = d['configurations']
                condition = np.array([row.g, row['T']], dtype=np.float32)
                if row.point_role == 'train_point':
                    x = ((spins[labels == 'train'].reshape(-1, 256).astype(np.int8) + 1) // 2).astype(np.uint8)
                    assert len(x) == row.n_train
                    xs.append(x); cs.append(np.tile(condition, (len(x), 1)))
                v = ((spins[labels == 'validation'].reshape(-1, 256).astype(np.int8) + 1) // 2).astype(np.uint8)
                assert len(v) == row.n_validation
                vs.append(v); vc.append(np.tile(condition, (len(v), 1))); vp.extend([int(pid)] * len(v))
                consumed.append({'point_id': int(pid), 'g': row.g, 'T': row['T'], 'role': row.point_role,
                                 'optimization_split': 'train' if row.point_role == 'train_point' else 'none',
                                 'selection_split': 'validation', 'test_split_used': False})
        if (pid + 1) % 10 == 0 or pid + 1 == len(plan):
            print(f'Checked source files {pid+1}/{len(plan)}', flush=True)
    if archive:
        archive.close()
    # Every training point contributes exactly the same number of samples per epoch.
    counts = plan.loc[plan.point_role == 'train_point', 'n_train']
    assert counts.nunique() == 1, 'Unequal point sizes require an explicit balanced sampler.'
    return {'train_x': torch.from_numpy(np.concatenate(xs)), 'train_c': torch.from_numpy(np.concatenate(cs)),
            'val_x': torch.from_numpy(np.concatenate(vs)), 'val_c': torch.from_numpy(np.concatenate(vc)),
            'val_pid': np.array(vp, dtype=int), 'consumed': consumed}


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


def augment(x, L=16):
    # Each sample receives independent symmetry transforms.
    s = x.reshape(-1, L, L)
    b = len(s)
    invert = torch.rand(b, 1, 1, device=x.device) < .5
    s = torch.where(invert, 1 - s, s)
    transpose = torch.rand(b, 1, 1, device=x.device) < .5
    s = torch.where(transpose, s.transpose(1, 2), s)
    shifts = torch.randint(L, (b, 2), device=x.device)
    axis = torch.arange(L, device=x.device)
    r = (axis[None, :, None] + shifts[:, 0, None, None]) % L
    c = (axis[None, None, :] + shifts[:, 1, None, None]) % L
    return s[torch.arange(b, device=x.device)[:, None, None], r, c].reshape(-1, L * L)


@torch.no_grad()
def evaluate_validation(model, data, plan, device, batch_size=1024):
    sums = np.zeros(len(plan), dtype=np.float64)
    counts = np.zeros(len(plan), dtype=np.int64)
    for start in range(0, len(data['val_x']), batch_size):
        stop = start + batch_size
        x = data['val_x'][start:stop].to(device=device, dtype=torch.float32)
        c = data['val_c'][start:stop].to(device)
        nll = (-model.log_prob(x, c) / model.n_sites).cpu().numpy()
        ids = data['val_pid'][start:stop]
        np.add.at(sums, ids, nll); np.add.at(counts, ids, 1)
    ids = np.flatnonzero(counts)
    table = plan.loc[ids, ['g', 'T', 'point_role']].copy()
    table['point_id'] = ids
    table['validation_nll_per_spin'] = sums[ids] / counts[ids]
    seen = float(table.loc[table.point_role == 'train_point', 'validation_nll_per_spin'].mean())
    unseen = float(table.loc[table.point_role == 'validation_unseen_T', 'validation_nll_per_spin'].mean())
    # Equal weight to seen-condition and held-out-temperature families.
    score = .5 * (seen + unseen)
    assert np.isfinite([score, seen, unseen]).all()
    return score, seen, unseen, table


def atomic_save(obj, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, temporary)
    temporary.replace(path)


def observables(bits, g, L=16):
    s = (2 * bits.astype(np.int32) - 1).reshape(-1, L, L)
    down, right = np.roll(s, -1, 1), np.roll(s, -1, 2)
    nn = (s * (down + right)).sum((1, 2))
    nnn = (s * (np.roll(down, -1, 2) + np.roll(down, 1, 2))).sum((1, 2))
    parity = 1 - 2 * (np.arange(L) % 2)
    mx = (s * parity[None, None, :]).mean((1, 2))
    my = (s * parity[None, :, None]).mean((1, 2))
    return {'energy_per_spin': (-nn + g * nnn) / (L*L), 'abs_m': np.abs(s.mean((1, 2))), 'stripe_strength': mx*mx + my*my}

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


def bounded_refinement(base_state,seed,data,plan,config,out,device):
    out.mkdir(parents=True,exist_ok=True)
    model=initialize_residual(base_state,seed,device,config)
    optimizer=torch.optim.Adam([
        {'params':model.base.parameters(),'lr':config['base_lr']},
        {'params':model.local.parameters(),'lr':config['local_lr']}],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.5,patience=4)
    history=[];stale=0;first_epoch=1;previous_seconds=0.
    score,seen,unseen,table=evaluate_validation(model,data,plan,device,batch_size=256)
    best=score;best_epoch=0
    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    initial_metrics=dict(score=score,seen=seen,unseen=unseen)
    checkpoint=out/'last_checkpoint.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['config']==config and saved['seed']==seed
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        for group in optimizer.state.values():
            for key,value in group.items():
                if torch.is_tensor(value):group[key]=value.to(device)
        scheduler.load_state_dict(saved['scheduler'])
        history=saved['history'];best=saved['best_score'];best_epoch=saved['best_epoch'];stale=saved['stale']
        best_state=saved['best_model'];first_epoch=saved['epoch']+1
        previous_seconds=saved['spent_training_seconds'];initial_metrics=saved['initial_metrics']
        torch.set_rng_state(saved['cpu_rng'])
        if device.type=='cuda' and saved['cuda_rng'] is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
        print(f'Resuming seed {seed} after epoch {saved["epoch"]}.',flush=True)
    if device.type=='cuda':torch.cuda.synchronize()
    session_start=time.perf_counter();stop_reason='epoch_limit'
    for epoch in range(first_epoch,config['max_epochs']+1):
        elapsed=previous_seconds+time.perf_counter()-session_start
        if elapsed>=config['max_seconds_per_seed']:
            stop_reason='time_budget';break
        if stale>=config['patience']:
            stop_reason='early_stopping';break
        if device.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();model.train();order=torch.randperm(len(data['train_x']));train_sum=0.
        for left in range(0,len(order),config['batch_size']):
            ix=order[left:left+config['batch_size']]
            x=data['train_x'][ix].to(device=device,dtype=torch.float32)
            c=data['train_c'][ix].to(device);x=augment(x,config['L'])
            optimizer.zero_grad(set_to_none=True)
            loss=-model.log_prob(x,c).mean()/model.n_sites
            if not torch.isfinite(loss):raise RuntimeError('Non-finite refinement loss.')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            train_sum+=float(loss.detach())*len(ix)
        model.eval();score,seen,unseen,table=evaluate_validation(model,data,plan,device,batch_size=256)
        scheduler.step(score)
        improved=score<best-config['min_delta']
        if improved:
            best=score;best_epoch=epoch;stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if device.type=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        history.append(dict(epoch=epoch,training_nll_per_spin=train_sum/len(order),seen_validation_nll=seen,
                            unseen_T_validation_nll=unseen,selection_score=score,epoch_seconds=seconds,new_best=bool(improved)))
        elapsed=previous_seconds+time.perf_counter()-session_start
        state=dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                   best_model=best_state,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                   config=config,seed=seed,epoch=epoch,history=history,best_score=best,best_epoch=best_epoch,
                   stale=stale,spent_training_seconds=elapsed,initial_metrics=initial_metrics,
                   cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
        atomic_save(state,checkpoint)
        pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
        print(f'Seed {seed} epoch {epoch:02d}/{config["max_epochs"]} | val {score:.6f} '
              f'| new-T {unseen:.6f} | {seconds:.1f}s | budget {elapsed:.0f}/{config["max_seconds_per_seed"]}s',flush=True)
        if epoch==3:
            median=float(np.median([r['epoch_seconds'] for r in history[-3:]]))
            print('Measured per-seed remaining upper budget (minutes):',
                  round(min((config['max_epochs']-epoch)*median,max(0.,config['max_seconds_per_seed']-elapsed))/60,1),flush=True)
    elapsed=previous_seconds+time.perf_counter()-session_start
    if elapsed>=config['max_seconds_per_seed']:stop_reason='time_budget'
    elif stale>=config['patience']:stop_reason='early_stopping'
    model.load_state_dict(best_state);model.eval()
    final_score,seen,unseen,table=evaluate_validation(model,data,plan,device,batch_size=256)
    table.to_csv(out/'best_validation_by_point.csv',index=False)
    atomic_save(dict(model=best_state,config=config,seed=seed,best_epoch=best_epoch,
                     selection_score=final_score,pretrained_base_shared=True,final_test_evaluated=False),out/'best_model.pt')
    status=dict(seed=seed,training_completed=True,completed_epochs=len(history),best_epoch=best_epoch,
                selection_score=final_score,seen_validation_nll=seen,unseen_T_validation_nll=unseen,
                initial_metrics=initial_metrics,stop_reason=stop_reason,spent_training_seconds=elapsed,
                shared_pretrained_base=True,independent_from_scratch_training=False)
    (out/'training_status.json').write_text(json.dumps(status,indent=2))
    return model,status


@torch.no_grad()
def development_overlap(generator,scorer,data,plan,point_ids,device,seed,n=256):
    rows=[]
    for pid in point_ids:
        point=plan.loc[pid];g=float(point.g);T=float(point['T'])
        assert point.point_role in ('train_point','validation_unseen_T')
        torch.manual_seed(seed+int(pid))
        if device.type=='cuda':torch.cuda.manual_seed_all(seed+int(pid))
        c=torch.tensor([[g,T]],device=device).repeat(n,1)
        generated,seq=generator.sample(c)
        x=generated.cpu();cx=c.cpu();lqy=scorer.log_prob(x,cx).numpy().astype(np.float64)
        mismatch=float(np.max(abs(lqy-seq.cpu().numpy())))
        if mismatch>.002:raise RuntimeError('Development generation/scoring mismatch.')
        ref=data['val_x'][data['val_pid']==pid].float()
        cr=torch.tensor([[g,T]]).repeat(len(ref),1)
        lqx=scorer.log_prob(ref,cr).numpy().astype(np.float64)
        ys=x.numpy();xs=ref.numpy()
        yobs=observables(ys,g);xobs=observables(xs,g)
        log_alpha=-256*(yobs['energy_per_spin'][None,:]-xobs['energy_per_spin'][:,None])/T+lqx[:,None]-lqy[None,:]
        overlap=float(np.exp(np.minimum(0.,log_alpha)).mean())
        rows.append(dict(point_id=int(pid),g=g,T=T,point_role=point.point_role,
            offline_equilibrium_acceptance_indicator=overlap,
            generated_energy_mean=float(yobs['energy_per_spin'].mean()),reference_energy_mean=float(xobs['energy_per_spin'].mean()),
            generated_abs_m_mean=float(yobs['abs_m'].mean()),reference_abs_m_mean=float(xobs['abs_m'].mean()),
            generated_stripe_mean=float(yobs['stripe_strength'].mean()),reference_stripe_mean=float(xobs['stripe_strength'].mean()),
            generated_samples=n,reference_validation_samples=len(ref),max_logq_error=mismatch,
            actual_chain_benchmark=False))
        print(f'Development overlap g={g}, T={T}: {overlap:.4f} (offline indicator, not a chain acceptance measurement)',flush=True)
    return pd.DataFrame(rows)
