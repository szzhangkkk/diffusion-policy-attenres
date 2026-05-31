#!/usr/bin/env python3
"""
Push-T Benchmark: Original UNet vs AttenRes UNet
Trains both models on real Push-T lowdim data, compares loss curves.
Dataset and outputs all in D:/real-stanford/
"""
import sys, os, time
# Force unbuffered
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', 1)
sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', 1)

sys.path.insert(0, '/mnt/d/real-stanford')
os.chdir('/mnt/d/real-stanford')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from einops import reduce
import tqdm

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.dataset.pusht_dataset import PushTLowdimDataset
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D as OrigUNet
from diffusion_policy.model.diffusion.conditional_unet1d_attenres import ConditionalUnet1D as AttenResUNet
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.pytorch_util import dict_apply

# ═══════════════════════════════════════════════════════════════════════
# Config — scaled for RTX 4060 8GB
# ═══════════════════════════════════════════════════════════════════════
ZARR_PATH = 'data/pusht/pusht_cchi_v7_replay.zarr'
HORIZON = 16
N_OBS_STEPS = 2
N_ACTION_STEPS = 8
OBS_DIM = 20
ACTION_DIM = 2
PAD_BEFORE = N_OBS_STEPS - 1    # =1
PAD_AFTER = N_ACTION_STEPS - 1   # =7
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Reduced model for 4060 (paper: [256,512,1024] with batch 256)
MODEL_DOWN_DIMS = [128, 256, 512]
DIFF_STEP_EMBED = 256
NUM_TRAIN_TIMESTEPS = 100

print(f"Device: {DEVICE}")
print(f"Model: down_dims={MODEL_DOWN_DIMS}, batch={BATCH_SIZE}, epochs={EPOCHS}")

# ═══════════════════════════════════════════════════════════════════════
# Load Push-T dataset
# ═══════════════════════════════════════════════════════════════════════
print("\nLoading Push-T dataset...")
dataset = PushTLowdimDataset(
    zarr_path=ZARR_PATH, horizon=HORIZON,
    pad_before=PAD_BEFORE, pad_after=PAD_AFTER,
    seed=42, val_ratio=0.02, max_train_episodes=90,
)
val_dataset = dataset.get_validation_dataset()
normalizer = dataset.get_normalizer()

train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=False)

print(f"Train episodes: {dataset.replay_buffer.n_episodes}, "
      f"samples: {len(dataset)}, val: {len(val_dataset)}")

# ═══════════════════════════════════════════════════════════════════════
# Build models
# ═══════════════════════════════════════════════════════════════════════
def build_model(unet_cls, **extra):
    unet = unet_cls(
        input_dim=ACTION_DIM,
        global_cond_dim=OBS_DIM * N_OBS_STEPS,  # 40
        diffusion_step_embed_dim=DIFF_STEP_EMBED,
        down_dims=MODEL_DOWN_DIMS,
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
        **extra,
    )
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=NUM_TRAIN_TIMESTEPS,
        beta_start=0.0001, beta_end=0.02,
        beta_schedule='squaredcos_cap_v2',
        variance_type='fixed_small',
        clip_sample=True,
        prediction_type='epsilon',
    )
    return unet, noise_scheduler

orig_unet, orig_scheduler = build_model(OrigUNet)
atten_unet, atten_scheduler = build_model(AttenResUNet, use_atten_res=True)

orig_unet.to(DEVICE)
atten_unet.to(DEVICE)

def compute_loss(unet, scheduler, batch):
    """Replicate DiffusionUnetLowdimPolicy.compute_loss"""
    device = next(unet.parameters()).device
    # Data from DataLoader is on CPU; normalizer works on CPU
    nobs = normalizer['obs'].normalize(batch['obs'].cpu() if batch['obs'].is_cuda else batch['obs']).to(device)
    naction = normalizer['action'].normalize(batch['action'].cpu() if batch['action'].is_cuda else batch['action']).to(device)
    global_cond = nobs[:, :N_OBS_STEPS, :].reshape(nobs.shape[0], -1)
    trajectory = naction  # pred_action_steps_only=False
    noise = torch.randn(trajectory.shape, device=device)
    timesteps = torch.randint(0, scheduler.config.num_train_timesteps,
                              (trajectory.shape[0],)).long()
    noisy = scheduler.add_noise(trajectory.cpu(), noise.cpu(), timesteps).to(device)
    pred = unet(noisy, timesteps.to(device), global_cond=global_cond)
    loss = nn.functional.mse_loss(pred, noise)
    return loss

# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════
orig_opt = torch.optim.AdamW(orig_unet.parameters(), lr=LR, betas=(0.95, 0.999),
                              eps=1e-8, weight_decay=1e-6)
atten_opt = torch.optim.AdamW(atten_unet.parameters(), lr=LR, betas=(0.95, 0.999),
                               eps=1e-8, weight_decay=1e-6)

orig_params = sum(p.numel() for p in orig_unet.parameters())
atten_params = sum(p.numel() for p in atten_unet.parameters())
print(f"\nOriginal UNet params: {orig_params:,}")
print(f"AttenRes UNet params: {atten_params:,} (+{(atten_params/orig_params - 1)*100:.1f}%)")

# Track losses
orig_train_losses, atten_train_losses = [], []
orig_val_losses, atten_val_losses = [], []

print(f"\n{'='*65}")
print(f"  PUSH-T TRAINING — {EPOCHS} epochs")
print(f"{'='*65}")
print(f"{'Epoch':>6}  {'Orig Train':>12}  {'Atten Train':>13}  {'Orig Val':>11}  {'Atten Val':>12}")
print("-" * 60)

start_time = time.time()

for epoch in range(1, EPOCHS + 1):
    # ── Train Original ──
    orig_unet.train()
    o_losses = []
    for batch in train_loader:
        batch = dict_apply(batch, lambda x: x.to(DEVICE))
        orig_opt.zero_grad()
        loss = compute_loss(orig_unet, orig_scheduler, batch)
        loss.backward()
        orig_opt.step()
        o_losses.append(loss.item())
    orig_train_losses.append(np.mean(o_losses))

    # ── Train AttenRes ──
    atten_unet.train()
    a_losses = []
    for batch in train_loader:
        batch = dict_apply(batch, lambda x: x.to(DEVICE))
        atten_opt.zero_grad()
        loss = compute_loss(atten_unet, atten_scheduler, batch)
        loss.backward()
        atten_opt.step()
        a_losses.append(loss.item())
    atten_train_losses.append(np.mean(a_losses))

    # ── Validation ──
    if epoch % 10 == 0:
        orig_unet.eval()
        atten_unet.eval()
        with torch.no_grad():
            ov, av = [], []
            for batch in val_loader:
                batch = dict_apply(batch, lambda x: x.to(DEVICE))
                ov.append(compute_loss(orig_unet, orig_scheduler, batch).item())
                av.append(compute_loss(atten_unet, atten_scheduler, batch).item())
            orig_val_losses.append((epoch, np.mean(ov)))
            atten_val_losses.append((epoch, np.mean(av)))

    if epoch % 10 == 0:
        ov_str = f"{orig_val_losses[-1][1]:.6f}" if orig_val_losses else "-"
        av_str = f"{atten_val_losses[-1][1]:.6f}" if atten_val_losses else "-"
        print(f"{epoch:>6}  {orig_train_losses[-1]:>12.6f}  {atten_train_losses[-1]:>13.6f}  "
              f"{ov_str:>11}  {av_str:>12}")

elapsed = time.time() - start_time
print(f"\nTraining completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")

# ═══════════════════════════════════════════════════════════════════════
# Results
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*65}")
print(f"  PUSH-T RESULTS SUMMARY")
print(f"{'='*65}")

print(f"\n  Original UNet:")
print(f"    Initial train loss: {orig_train_losses[0]:.6f}")
print(f"    Final train loss:   {orig_train_losses[-1]:.6f}")
print(f"    Best val loss:      {min(v for _,v in orig_val_losses):.6f}")

print(f"\n  AttenRes UNet:")
print(f"    Initial train loss: {atten_train_losses[0]:.6f}")
print(f"    Final train loss:   {atten_train_losses[-1]:.6f}")
print(f"    Best val loss:      {min(v for _,v in atten_val_losses):.6f}")

# ── Loss reduction ──
o_reduction = (1 - orig_train_losses[-1]/orig_train_losses[0]) * 100
a_reduction = (1 - atten_train_losses[-1]/atten_train_losses[0]) * 100
print(f"\n  Original reduction:  {o_reduction:.1f}%")
print(f"  AttenRes reduction:  {a_reduction:.1f}%")

# ── Loss curve (ASCII) ──
print(f"\n{'─'*65}")
print("  LOSS CONVERGENCE CURVE")
print(f"{'─'*65}")

def smooth(arr, w=5):
    if len(arr) <= w: return arr
    return [np.mean(arr[i:i+w]) for i in range(0, len(arr)-w+1, max(1, (len(arr)-w)//40))]

o_smooth = smooth(orig_train_losses)
a_smooth = smooth(atten_train_losses)
max_h = 20
all_max = max(max(o_smooth), max(a_smooth))
pts = min(len(o_smooth), len(a_smooth))

print(f"\n  {'O = Original':>25}  {'A = AttenRes':>25}")
for i in range(pts):
    o_h = int(o_smooth[i] / all_max * max_h)
    a_h = int(a_smooth[i] / all_max * max_h)
    print(f"  {'█'*o_h:<25}  {'█'*a_h:<25}")

# ── Compare same-epoch values ──  
print(f"\n{'─'*65}")
print("  HEAD-TO-HEAD COMPARISON")
print(f"{'─'*65}")
better = sum(1 for o,a in zip(atten_train_losses, orig_train_losses) if a < o)
worse = sum(1 for o,a in zip(atten_train_losses, orig_train_losses) if a > o)
print(f"  AttenRes better: {better}/{EPOCHS} epochs ({better/EPOCHS*100:.0f}%)")
print(f"  Original better:  {worse}/{EPOCHS} epochs ({worse/EPOCHS*100:.0f}%)")

# Late-stage comparison (last 50 epochs)
late_o = np.mean(orig_train_losses[-50:])
late_a = np.mean(atten_train_losses[-50:])
print(f"\n  Late-stage (last 50 epochs) mean loss:")
print(f"    Original: {late_o:.6f}")
print(f"    AttenRes: {late_a:.6f}")

print(f"\n{'='*65}")
print("  Push-T BENCHMARK DONE")
print(f"{'='*65}")
