#!/usr/bin/env python3
"""
Push-T Benchmark: Original vs AttenRes — GPU-preloaded for WSL speed.
All data loaded once into GPU, then train without I/O overhead.
"""
import sys, os, time
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', 1)
sys.path.insert(0, '/mnt/d/real-stanford')
os.chdir('/mnt/d/real-stanford')

import torch, numpy as np
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.dataset.pusht_dataset import PushTLowdimDataset
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D as OrigUNet
from diffusion_policy.model.diffusion.conditional_unet1d_attenres import ConditionalUnet1D as AttenResUNet

DEVICE = torch.device('cuda')
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-4
MODEL_DOWN_DIMS = [128, 256, 512]

print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch: {BATCH_SIZE}")

# ═══ Load dataset once ═══
print("Loading Push-T dataset (one-time)...")
ds = PushTLowdimDataset(zarr_path='data/pusht/pusht_cchi_v7_replay.zarr',
    horizon=16, pad_before=1, pad_after=7, seed=42, val_ratio=0.02, max_train_episodes=90)
n = ds.get_normalizer()

# Extract all samples into GPU tensors
print("Moving all data to GPU...")
all_obs, all_actions, all_global_cond = [], [], []
for i in range(len(ds)):
    item = ds[i]
    obs = item['obs'].numpy()
    act = item['action'].numpy()
    nobs = n['obs'].normalize(torch.from_numpy(obs)).numpy()
    nact = n['action'].normalize(torch.from_numpy(act)).numpy()
    all_obs.append(nobs)
    all_actions.append(nact)

# Stack and move to GPU
train_obs = torch.from_numpy(np.stack(all_obs)).float().to(DEVICE)
train_act = torch.from_numpy(np.stack(all_actions)).float().to(DEVICE)
train_global = train_obs[:, :2, :].reshape(train_obs.shape[0], -1)

n_samples = train_obs.shape[0]
print(f"Train: {n_samples} samples, {train_obs.shape[1]} horizon, {train_obs.shape[2]} obs_dim")
print(f"GPU memory used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ═══ Build models ═══
def build_model(unet_cls, **kw):
    return unet_cls(input_dim=2, global_cond_dim=40, diffusion_step_embed_dim=256,
                    down_dims=MODEL_DOWN_DIMS, kernel_size=5, n_groups=8,
                    cond_predict_scale=True, **kw)

orig = build_model(OrigUNet).to(DEVICE)
atten = build_model(AttenResUNet, use_atten_res=True).to(DEVICE)

scheduler = DDPMScheduler(num_train_timesteps=100, beta_start=0.0001, beta_end=0.02,
    beta_schedule='squaredcos_cap_v2', variance_type='fixed_small',
    clip_sample=True, prediction_type='epsilon')

orig_opt = torch.optim.AdamW(orig.parameters(), lr=LR, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)
atten_opt = torch.optim.AdamW(atten.parameters(), lr=LR, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)

print(f"Original params: {sum(p.numel() for p in orig.parameters()):,}")
print(f"AttenRes params: {sum(p.numel() for p in atten.parameters()):,}")

# ═══ Training loop (GPU-native, no I/O) ═══
print(f"\n{'='*55}")
print(f"  TRAINING {EPOCHS} epochs (GPU-native, no disk I/O)")
print(f"{'='*55}")
print(f"{'Epoch':>5}  {'Orig Loss':>10}  {'Atten Loss':>10}  {'Time':>8}")
print("-" * 40)

orig_losses, atten_losses = [], []

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()

    # Shuffle indices
    idx = torch.randperm(n_samples, device=DEVICE)

    # ── Train Original ──
    orig.train()
    o_loss_sum = 0.0
    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        bidx = idx[start:end]
        traj = train_act[bidx]
        gc = train_global[bidx]
        noise = torch.randn_like(traj)
        ts = torch.randint(0, 100, (traj.shape[0],))
        noisy = scheduler.add_noise(traj.cpu(), noise.cpu(), ts).to(DEVICE)

        orig_opt.zero_grad()
        pred = orig(noisy, ts.to(DEVICE), global_cond=gc)
        loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        orig_opt.step()
        o_loss_sum += loss.item() * traj.shape[0]

    orig_losses.append(o_loss_sum / n_samples)

    # ── Train AttenRes ──
    atten.train()
    a_loss_sum = 0.0
    for start in range(0, n_samples, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_samples)
        bidx = idx[start:end]
        traj = train_act[bidx]
        gc = train_global[bidx]
        noise = torch.randn_like(traj)
        ts = torch.randint(0, 100, (traj.shape[0],))
        noisy = scheduler.add_noise(traj.cpu(), noise.cpu(), ts).to(DEVICE)

        atten_opt.zero_grad()
        pred = atten(noisy, ts.to(DEVICE), global_cond=gc)
        loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        atten_opt.step()
        a_loss_sum += loss.item() * traj.shape[0]

    atten_losses.append(a_loss_sum / n_samples)

    dt = time.time() - t0
    if epoch % 5 == 0:
        print(f"{epoch:>5}  {orig_losses[-1]:>10.6f}  {atten_losses[-1]:>10.6f}  {dt:>7.1f}s")

# ═══ Results ═══
print(f"\n{'='*55}")
print("  RESULTS")
print(f"{'='*55}")

print(f"\n Original UNet:")
print(f"   Init loss: {orig_losses[0]:.6f}  →  Final: {orig_losses[-1]:.6f}")
print(f"   Reduction: {(1-orig_losses[-1]/orig_losses[0])*100:.1f}%")

print(f"\n AttenRes UNet:")
print(f"   Init loss: {atten_losses[0]:.6f}  →  Final: {atten_losses[-1]:.6f}")
print(f"   Reduction: {(1-atten_losses[-1]/atten_losses[0])*100:.1f}%")

better = sum(1 for a,o in zip(atten_losses, orig_losses) if a < o)
print(f"\n AttenRes won {better}/{EPOCHS} epochs ({better/EPOCHS*100:.0f}%)")

# Last 10 avg
lo = np.mean(orig_losses[-10:])
la = np.mean(atten_losses[-10:])
print(f" Last 10 avg:  Orig={lo:.6f}  AttenRes={la:.6f}")

# ASCII loss curve
print(f"\n{'─'*55}")
print("  LOSS CURVE (O=Original  A=AttenRes)")
print(f"{'─'*55}")
def ds(arr, bins=30):
    s = len(arr) // bins
    return [np.mean(arr[i*s:(i+1)*s]) for i in range(bins)]
o_ds, a_ds = ds(orig_losses), ds(atten_losses)
mx = max(max(o_ds), max(a_ds))
for o, a in zip(o_ds, a_ds):
    print(f"  {'█'*int(o/mx*25):<25}  {'█'*int(a/mx*25):<25}")

print(f"\n{'='*55}")
print("  DONE — check D:/real-stanford/train_output2.log")
print(f"{'='*55}")
