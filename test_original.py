"""
Minimal reproduction test for Diffusion Policy (original)
Tests the ConditionalResidualBlock1D and ConditionalUnet1D forward pass.
"""
import sys
sys.path.insert(0, '/mnt/d/real-stanford')

import torch
import torch.nn as nn
import einops

# Test 1: ConditionalResidualBlock1D direct test
print("=" * 60)
print("TEST 1: ConditionalResidualBlock1D (原始)")
print("=" * 60)

from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalResidualBlock1D

# (B, C, T) = (batch, channels, timesteps)
x = torch.randn(2, 64, 16)   # input
cond = torch.randn(2, 256)    # condition (diffusion step encoding)

# in_channels=64, out_channels=128
block = ConditionalResidualBlock1D(
    in_channels=64,
    out_channels=128,
    cond_dim=256,
    kernel_size=3,
    n_groups=8,
    cond_predict_scale=False,
)

out = block(x, cond)
print(f"Input shape: {x.shape}")
print(f"Output shape: {out.shape}")
print(f"Params: {sum(p.numel() for p in block.parameters()):,}")

# Show residual connection detail
print(f"\nResidual connection type: {type(block.residual_conv).__name__}")
if isinstance(block.residual_conv, nn.Conv1d):
    print(f"  Conv1d: in={block.residual_conv.in_channels}, "
          f"out={block.residual_conv.out_channels}, kernel=1")
else:
    print(f"  Identity (same channels, no transform)")


# Test 2: Same-channels residual (Identity)
print("\n" + "=" * 60)
print("TEST 2: Same-channels residual (Identity path)")
print("=" * 60)

block_same = ConditionalResidualBlock1D(
    in_channels=128,
    out_channels=128,  # same channels
    cond_dim=256,
)
x2 = torch.randn(2, 128, 16)
out2 = block_same(x2, cond)
print(f"Input shape: {x2.shape}")
print(f"Output shape: {out2.shape}")
print(f"Residual connection type: {type(block_same.residual_conv).__name__}")


# Test 3: Full UNet forward pass
print("\n" + "=" * 60)
print("TEST 3: ConditionalUnet1D full forward pass")
print("=" * 60)

from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

model = ConditionalUnet1D(
    input_dim=2,
    global_cond_dim=None,
    diffusion_step_embed_dim=128,
    down_dims=[64, 128, 256],
    kernel_size=5,
    n_groups=8,
    cond_predict_scale=True,
)

sample = torch.randn(4, 16, 2)  # (B, T, dim)
timesteps = torch.randint(0, 100, (4,))

with torch.no_grad():
    output = model(sample, timesteps)

print(f"Input shape:  {sample.shape}")
print(f"Output shape: {output.shape}")
print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
print(f"Output min/max: {output.min().item():.4f} / {output.max().item():.4f}")
print(f"Output mean/std: {output.mean().item():.4f} / {output.std().item():.4f}")

print("\n" + "=" * 60)
print("ALL ORIGINAL TESTS PASSED")
print("=" * 60)
