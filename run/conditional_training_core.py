"""Conditional MADE training, frozen split, validation-only model selection."""
from pathlib import Path
import io, json, hashlib, time, zipfile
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
def check_autoregressive(model, device):
    x = torch.randint(2, (5, model.n_sites), device=device).float()
    c = torch.tensor([[.3, .8], [.5, 1.2], [.7, 2], [.4, 1.4], [.6, 3]], device=device)
    base = model(x, c)
    for k in range(model.n_sites):
        y = x.clone(); y[:, k:] = 1 - y[:, k:]
        torch.testing.assert_close(model(y, c)[:, :k+1], base[:, :k+1], atol=1e-6, rtol=1e-5)
    sample, seq = model.sample(c)
    torch.testing.assert_close(seq, model.log_prob(sample, c), atol=2e-3, rtol=2e-5)
    return {'all_sites_autoregressive': True, 'sequential_log_probability_agrees': True,
            'max_log_probability_error': float((seq - model.log_prob(sample, c)).abs().max())}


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


def train_model(model, data, plan, config, out, device, resume_from=None):
    out.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=5)
    history, best, stale, start_epoch = [], float('inf'), 0, 1
    best_weights = None
    if resume_from:
        state = torch.load(resume_from, map_location='cpu', weights_only=False)
        assert state['config'] == config, 'Resume config must match the original config.'
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        # Move optimizer state to the active device after CPU-safe checkpoint loading.
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value): values[key] = value.to(device)
        scheduler.load_state_dict(state['scheduler'])
        history, best, stale = state['history'], state['best_score'], state['stale']
        best_weights = state['best_model']
        start_epoch = state['epoch'] + 1
        torch.set_rng_state(state['cpu_rng'])
        if device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    for epoch in range(start_epoch, config['max_epochs'] + 1):
        if stale >= config['patience']:
            break
        if device.type == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(data['train_x']))
        loss_sum = 0.
        for left in range(0, len(permutation), config['batch_size']):
            ix = permutation[left:left + config['batch_size']]
            x = data['train_x'][ix].to(device=device, dtype=torch.float32)
            c = data['train_c'][ix].to(device)
            x = augment(x)
            optimizer.zero_grad(set_to_none=True)
            loss = -model.log_prob(x, c).mean() / model.n_sites
            assert torch.isfinite(loss), 'Non-finite training objective.'
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ix)
        model.eval()
        score, seen, unseen, table = evaluate_validation(model, data, plan, device)
        scheduler.step(score)
        improved = score < best - config['min_delta']
        if improved:
            best, stale = score, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if device.type == 'cuda': torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        history.append({'epoch': epoch, 'augmented_training_nll_per_spin': loss_sum / len(permutation),
                        'seen_validation_nll_per_spin': seen, 'unseen_T_validation_nll_per_spin': unseen,
                        'selection_score': score, 'epoch_seconds': seconds,
                        'learning_rate': optimizer.param_groups[0]['lr'], 'new_best': bool(improved)})
        state = {'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 'best_model': best_weights, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                 'config': config, 'epoch': epoch, 'history': history, 'best_score': best, 'stale': stale,
                 'cpu_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        atomic_save(state, out / 'last_checkpoint.pt')
        if improved:
            atomic_save({'model': best_weights, 'config': config, 'epoch': epoch,
                         'selection_score': best, 'test_evaluated': False}, out / 'best_model.pt')
            table.to_csv(out / 'best_validation_by_point.csv', index=False)
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
        print(f'Epoch {epoch:03d}/{config["max_epochs"]} | train {loss_sum/len(permutation):.5f}'
              f' | seen val {seen:.5f} | new-T val {unseen:.5f} | {seconds:.1f}s'
              f' | best {best:.5f} | patience {stale}/{config["patience"]}', flush=True)
        if epoch == 3:
            recent = np.median([r['epoch_seconds'] for r in history[-3:]])
            print(f'Measured upper-budget estimate: {(config["max_epochs"]-epoch)*recent/60:.1f} more minutes '
                  '(before early stopping; excludes generation checks).', flush=True)
        if stale >= config['patience']:
            print('Early stopping reached.', flush=True)
            break
    if best_weights is None:
        raise RuntimeError('No completed training epoch. Check the previous output.')
    model.load_state_dict(best_weights)
    model.eval()
    # Ensure resumed runs into a new folder also export the best checkpoint and point table.
    best_row = [r for r in history if r['new_best']][-1]
    atomic_save({'model': best_weights, 'config': config, 'epoch': best_row['epoch'],
                 'selection_score': best, 'test_evaluated': False}, out / 'best_model.pt')
    _, _, _, table = evaluate_validation(model, data, plan, device)
    table.to_csv(out / 'best_validation_by_point.csv', index=False)
    pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
    return pd.DataFrame(history)


def observables(bits, g, L=16):
    s = (2 * bits.astype(np.int32) - 1).reshape(-1, L, L)
    down, right = np.roll(s, -1, 1), np.roll(s, -1, 2)
    nn = (s * (down + right)).sum((1, 2))
    nnn = (s * (np.roll(down, -1, 2) + np.roll(down, 1, 2))).sum((1, 2))
    parity = 1 - 2 * (np.arange(L) % 2)
    mx = (s * parity[None, None, :]).mean((1, 2))
    my = (s * parity[None, :, None]).mean((1, 2))
    return {'energy_per_spin': (-nn + g * nnn) / (L*L), 'abs_m': np.abs(s.mean((1, 2))), 'stripe_strength': mx*mx + my*my}


@torch.no_grad()
def generation_checks(model, data, plan, device, out, n=256):
    # Development checks only. Never choose a final-test parameter point here.
    val_ids = sorted(np.unique(data['val_pid']).tolist())
    probes = []
    for g in [.3, .5, .7]:
        candidates = [i for i in val_ids if np.isclose(plan.loc[i, 'g'], g)]
        if candidates:
            probes.append(min(candidates, key=lambda i: abs(plan.loc[i, 'T'] - 1.2)))
    held_val = [i for i in val_ids if plan.loc[i, 'point_role'] == 'validation_unseen_T']
    if held_val:
        probes.extend([held_val[0], held_val[len(held_val)//2], held_val[-1]])
    rows = []
    for pid in sorted(set(probes)):
        row = plan.loc[pid]
        c = torch.tensor([[row.g, row['T']]], device=device, dtype=torch.float32).repeat(n, 1)
        generated, seq = model.sample(c)
        recomputed = model.log_prob(generated, c)
        torch.testing.assert_close(seq, recomputed, atol=2e-3, rtol=2e-5)
        generated = generated.cpu().numpy().astype(np.uint8)
        reference = data['val_x'][data['val_pid'] == pid].numpy()
        go, ro = observables(generated, row.g), observables(reference, row.g)
        for key in go:
            rows.append({'point_id': pid, 'g': row.g, 'T': row['T'], 'role': row.point_role,
                         'observable': key, 'raw_generated_mean': float(go[key].mean()),
                         'validation_reference_mean': float(ro[key].mean()),
                         'raw_generated_std': float(go[key].std()), 'validation_reference_std': float(ro[key].std()),
                         'generated_n': n, 'reference_n': len(reference)})
        np.savez_compressed(out / f'development_generated_g{row.g:.2f}_T{row["T"]:.2f}.npz',
                            bits=generated, g=row.g, T=row['T'], log_q=recomputed.cpu().numpy())
        print(f'Generated development samples: g={row.g}, T={row["T"]} (not a final test)', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'development_generation_checks.csv', index=False)
    return table
