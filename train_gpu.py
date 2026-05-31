#!/usr/bin/env python3
"""Push-T: Original vs AttenRes — pure GPU, no CPU roundtrips."""
import sys, os, time
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', 1)
sys.path.insert(0, '/mnt/d/real-stanford')
os.chdir('/mnt/d/real-stanford')

import torch, numpy as np, math
from diffusion_policy.dataset.pusht_dataset import PushTLowdimDataset
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D as O
from diffusion_policy.model.diffusion.conditional_unet1d_attenres import ConditionalUnet1D as A

DEV = torch.device('cuda')
B, E = 64, 50
print(f"Device: {DEV} | Epochs: {E} | Batch: {B}")

# ── GPU-native DDPM noise (no scheduler CPU roundtrips) ──
T = 100
betas = torch.linspace(0.0001**0.5, 0.02**0.5, T, device=DEV)**2
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)

def add_noise(x, noise, t):
    a = alphas_cumprod[t].view(-1, 1, 1)
    return a.sqrt() * x + (1 - a).sqrt() * noise

# ── Load data ──
print("Loading Push-T data (one-time)...")
ds = PushTLowdimDataset(zarr_path='data/pusht/pusht_cchi_v7_replay.zarr',
    horizon=16, pad_before=1, pad_after=7, seed=42, val_ratio=0.02, max_train_episodes=90)
n = ds.get_normalizer()

all_obs, all_act = [], []
for i in range(len(ds)):
    item = ds[i]
    all_obs.append(n['obs'].normalize(item['obs']))
    all_act.append(n['action'].normalize(item['action']))

obs = torch.stack(all_obs).float().to(DEV)
act = torch.stack(all_act).float().to(DEV)
gc = obs[:, :2, :].reshape(obs.shape[0], -1)
N = obs.shape[0]
print(f"Data: {N} samples on GPU | mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")

# ── Build models ──
cfg = dict(input_dim=2, global_cond_dim=40, diffusion_step_embed_dim=256,
           down_dims=[128,256,512], kernel_size=5, n_groups=8, cond_predict_scale=True)
orig = O(**cfg).to(DEV); atten = A(**cfg, use_atten_res=True).to(DEV)
o_opt = torch.optim.AdamW(orig.parameters(), lr=1e-4, betas=(0.95,0.999), eps=1e-8, weight_decay=1e-6)
a_opt = torch.optim.AdamW(atten.parameters(), lr=1e-4, betas=(0.95,0.999), eps=1e-8, weight_decay=1e-6)

print(f"Orig: {sum(p.numel() for p in orig.parameters()):,} | AttenRes: {sum(p.numel() for p in atten.parameters()):,}")

# ── Train ──
print(f"\n{'='*50}\n  PUSH-T — {E} epochs (pure GPU)\n{'='*50}")
print(f"{'Ep':>4} {'Orig':>10} {'AttenRes':>10} {'s':>6}")
print("-"*34)

o_hist, a_hist = [], []
t_start = time.time()

for ep in range(1, E+1):
    t0 = time.time()
    idx = torch.randperm(N, device=DEV)

    # Orig
    orig.train()
    o_sum = 0.0
    for s in range(0, N, B):
        e = min(s+B, N); bi = idx[s:e]
        tr, g = act[bi], gc[bi]; ns = torch.randn_like(tr)
        t = torch.randint(0, T, (ns.shape[0],), device=DEV)
        ny = add_noise(tr, ns, t)
        o_opt.zero_grad()
        loss = torch.nn.functional.mse_loss(orig(ny, t, global_cond=g), ns)
        loss.backward(); o_opt.step()
        o_sum += loss.item() * ns.shape[0]
    o_hist.append(o_sum/N)

    # AttenRes
    atten.train()
    a_sum = 0.0
    for s in range(0, N, B):
        e = min(s+B, N); bi = idx[s:e]
        tr, g = act[bi], gc[bi]; ns = torch.randn_like(tr)
        t = torch.randint(0, T, (ns.shape[0],), device=DEV)
        ny = add_noise(tr, ns, t)
        a_opt.zero_grad()
        loss = torch.nn.functional.mse_loss(atten(ny, t, global_cond=g), ns)
        loss.backward(); a_opt.step()
        a_sum += loss.item() * ns.shape[0]
    a_hist.append(a_sum/N)

    if ep % 5 == 0:
        print(f"{ep:>4} {o_hist[-1]:>10.6f} {a_hist[-1]:>10.6f} {time.time()-t0:>5.1f}")

# ── Results ──
print(f"\n{'='*50}\n  RESULTS (total: {time.time()-t_start:.0f}s)")
print(f"{'='*50}")
print(f"\n Orig:     {o_hist[0]:.6f} → {o_hist[-1]:.6f} ({(1-o_hist[-1]/o_hist[0])*100:.0f}%)")
print(f" AttenRes: {a_hist[0]:.6f} → {a_hist[-1]:.6f} ({(1-a_hist[-1]/a_hist[0])*100:.0f}%)")
w = sum(1 for a,o in zip(a_hist, o_hist) if a < o)
print(f" AttenRes better: {w}/{E} epochs")
print(f" Last 10 avg — Orig: {np.mean(o_hist[-10:]):.6f}  AttenRes: {np.mean(a_hist[-10:]):.6f}")

# ASCII plot
print(f"\n{'─'*50}\n  LOSS (O=Orig A=AttenRes)")
def ds(a, n=25):
    s = len(a)//n; return [np.mean(a[i*s:(i+1)*s]) for i in range(n)]
oo, aa = ds(o_hist), ds(a_hist); mx = max(max(oo), max(aa))
for o,a_ in zip(oo, aa):
    print(f"  {'█'*int(o/mx*20):<20} {'█'*int(a_/mx*20):<20}")

print(f"\n{'='*50}\n  DONE")
