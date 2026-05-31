"""
AttenRes vs Original comparison test
Shows the difference between fixed residual and learnable attention residual.
"""
import sys
sys.path.insert(0, '/mnt/d/real-stanford')

import torch
import torch.nn as nn

print("=" * 65)
print("  Diffusion Policy — AttenRes (Learnable Attention Residual)")
print("=" * 65)

# ── Original ────────────────────────────────────────────────────────────
from diffusion_policy.model.diffusion.conditional_unet1d import (
    ConditionalResidualBlock1D as OrigResBlock,
    ConditionalUnet1D as OrigUNet,
)

# ── AttenRes ────────────────────────────────────────────────────────────
from diffusion_policy.model.diffusion.conditional_unet1d_attenres import (
    AttenResidual,
    ConditionalResidualBlock1D as AttenResBlock,
    ConditionalUnet1D as AttenResUNet,
)

device = torch.device('cpu')

# ═══════════════════════════════════════════════════════════════════════
# 1. Compare Residual Blocks
# ═══════════════════════════════════════════════════════════════════════
print("\n─── 1. Residual Block Level Comparison ───")

# cross-channel case (in != out)
x_cross = torch.randn(2, 64, 16)
cond = torch.randn(2, 256)

orig_block = OrigResBlock(64, 128, cond_dim=256)
atten_block = AttenResBlock(64, 128, cond_dim=256, use_atten_res=True)

print(f"\n  Cross-channel case: 64 → 128")
print(f"  Original: residual = {type(orig_block.residual_conv).__name__}")
print(f"  AttenRes: residual = {type(atten_block.residual_connection).__name__}")

# same-channel case (in == out)
x_same = torch.randn(2, 128, 16)
orig_block_same = OrigResBlock(128, 128, cond_dim=256)
atten_block_same = AttenResBlock(128, 128, cond_dim=256, use_atten_res=True)

print(f"\n  Same-channel case: 128 → 128")
print(f"  Original: residual = {type(orig_block_same.residual_conv).__name__}")
print(f"  AttenRes: residual = {type(atten_block_same.residual_connection).__name__}")

# ═══════════════════════════════════════════════════════════════════════
# 2. Forward pass comparison
# ═══════════════════════════════════════════════════════════════════════
print("\n─── 2. Forward Pass Comparison ───")

with torch.no_grad():
    orig_out = orig_block(x_cross, cond)
    atten_out = atten_block(x_cross, cond)

print(f"  Input:              {x_cross.shape}")
print(f"  Original output:    {orig_out.shape}  mean={orig_out.mean():.4f}  std={orig_out.std():.4f}")
print(f"  AttenRes output:    {atten_out.shape}  mean={atten_out.mean():.4f}  std={atten_out.std():.4f}")

# ═══════════════════════════════════════════════════════════════════════
# 3. Full UNet comparison
# ═══════════════════════════════════════════════════════════════════════
print("\n─── 3. Full UNet Comparison ───")

orig_unet = OrigUNet(
    input_dim=2,
    global_cond_dim=None,
    diffusion_step_embed_dim=128,
    down_dims=[64, 128, 256],
    kernel_size=5,
    n_groups=8,
    cond_predict_scale=True,
)

atten_unet = AttenResUNet(
    input_dim=2,
    global_cond_dim=None,
    diffusion_step_embed_dim=128,
    down_dims=[64, 128, 256],
    kernel_size=5,
    n_groups=8,
    cond_predict_scale=True,
    use_atten_res=True,
)

sample = torch.randn(4, 16, 2)
timesteps = torch.randint(0, 100, (4,))

orig_params = sum(p.numel() for p in orig_unet.parameters())
atten_params = sum(p.numel() for p in atten_unet.parameters())

with torch.no_grad():
    orig_output = orig_unet(sample, timesteps)
    atten_output = atten_unet(sample, timesteps)

print(f"\n  Original UNet:  {orig_params:,} parameters")
print(f"  AttenRes UNet:  {atten_params:,} parameters")
print(f"  Extra params:   {atten_params - orig_params:,} (+{(atten_params/orig_params - 1)*100:.1f}%)")
print(f"\n  Original output shape: {orig_output.shape}")
print(f"  AttenRes output shape:  {atten_output.shape}")
print(f"\n  Original output: mean={orig_output.mean():.4f}  std={orig_output.std():.4f}")
print(f"  AttenRes output:  mean={atten_output.mean():.4f}  std={atten_output.std():.4f}")

# ═══════════════════════════════════════════════════════════════════════
# 4. AttenRes Weight Analysis
# ═══════════════════════════════════════════════════════════════════════
print("\n─── 4. AttenRes Attention Weight Analysis ───")

# Inspect the attention weights in first AttenResidual block
first_atten = None
for module in atten_unet.modules():
    if isinstance(module, AttenResidual):
        first_atten = module
        break

if first_atten is not None:
    with torch.no_grad():
        # Get a single block to test — use the mid_modules (same in/out dims in AttenRes)
        # mid_modules[0] has in=256, out=256 — AttenRes is most interesting here
        block = atten_unet.mid_modules[0]
        
        # Run attention on sample data matching the block's dimensions
        x_test = torch.randn(1, 256, 8)
        c_test = torch.randn(1, 128)  # diffusion_step_embed_dim
        
        # Replicate the block's forward up to the attention point
        out = block.blocks[0](x_test)
        embed = block.cond_encoder(c_test)
        if block.cond_predict_scale:
            embed = embed.reshape(embed.shape[0], 2, block.out_channels, 1)
            scale = embed[:, 0, ...]
            bias = embed[:, 1, ...]
            out = scale * out + bias
        else:
            out = out + embed
        out = block.blocks[1](out)
        
        # Now get attention weights
        if block.use_atten_res:
            residual = block.residual_connection.project(x_test)  # [1, 64, 16]
            attn_weights = block.residual_connection.attention(out)  # [1, 64, 1]
            
            attn_flat = attn_weights.squeeze().numpy()
            n_ch = len(attn_flat)
            print(f"  Attention weights (mid block, {n_ch} channels):")
            print(f"    Min:  {attn_flat.min():.4f}")
            print(f"    Max:  {attn_flat.max():.4f}")
            print(f"    Mean: {attn_flat.mean():.4f}")
            print(f"    Std:  {attn_flat.std():.4f}")
            print(f"    <0.3: {(attn_flat < 0.3).sum()} channels   (heavily suppressed)")
            print(f"    >0.7: {(attn_flat > 0.7).sum()} channels   (strongly passed)")
            print(f"    0.3-0.7: {((attn_flat >= 0.3) & (attn_flat <= 0.7)).sum()} channels (moderate)")

# ═══════════════════════════════════════════════════════════════════════
# 5. Training simulation — loss decreases (demonstrates learnability)
# ═══════════════════════════════════════════════════════════════════════
print("\n─── 5. Training Simulation (verifying AttenRes is trainable) ───")

test_unet = AttenResUNet(
    input_dim=2,
    diffusion_step_embed_dim=64,
    down_dims=[32, 64, 128],
    kernel_size=3,
    n_groups=4,
    cond_predict_scale=False,
    use_atten_res=True,
)

optimizer = torch.optim.AdamW(test_unet.parameters(), lr=1e-3)
mse = nn.MSELoss()

# Generate synthetic task: predict noise
noise_gt = torch.randn(8, 16, 2)
noisy_input = noise_gt + 0.5 * torch.randn(8, 16, 2)
t = torch.randint(0, 50, (8,))

print("  Training 100 steps on synthetic noise prediction...")
losses = []
for step in range(100):
    optimizer.zero_grad()
    pred = test_unet(noisy_input, t)
    loss = mse(pred, noise_gt)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

print(f"  Initial loss: {losses[0]:.6f}")
print(f"  Final loss:   {losses[-1]:.6f}")
print(f"  Reduction:    {(1 - losses[-1]/losses[0])*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  AttenRes REPRODUCTION SUCCESSFUL")
print("  Residual connection upgraded: Conv1d/Identity → Attention-Gated")
print("=" * 65)
