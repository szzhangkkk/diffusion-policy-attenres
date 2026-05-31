# Diffusion Policy — AttenRes 消融实验

> 基于 [Diffusion Policy (Cheng Chi et al.)](https://diffusion-policy.cs.columbia.edu/) 的复现与改进实验。
> 在 Push-T 任务上对比原版固定残差连接与可学习注意力门控残差（AttenRes）的性能差异。

---

## 项目背景

**Diffusion Policy** 是一种将扩散模型应用于机器人模仿学习的方法。核心思想：
- 人类遥控操作机械臂完成 Push-T（推 T 形块到目标位置）任务，录制示范数据
- 用 1D 条件 UNet 学习"根据观测预测下一步动作"的去噪过程
- 推理时从随机噪声出发，逐步去噪生成 16 步动作轨迹

本仓库在原始 Diffusion Policy 基础上，进行了 **AttenRes（注意力门控残差）改造实验**：
- 将 UNet 中固定的 `Conv1d`/`Identity` 残差连接替换为**可学习的通道注意力门控**
- 在 Push-T 基准上对比原版与 AttenRes 的收敛性能和最终效果

---

## 实验结果

### 配置

| 参数 | 值 |
|---|---|
| 设备 | NVIDIA RTX 4060 8GB (WSL) |
| UNet | down_dims=[128,256,512], kernel_size=5 |
| 数据集 | Push-T lowdim (90 episodes) |
| 训练 | 50 epochs, batch_size=64, AdamW(lr=1e-4) |
| 条件 | horizon=16, obs_dim=20, action_dim=2 |

### 对比结果

```
Epoch     Orig Loss    AttenRes Loss
   5      0.127613      0.130368
  10      0.103771      0.114619
  20      0.086259      0.090061
  30      0.078618      0.080302
  40      0.069677      0.073098
  50      0.067376      0.067058
```

| 指标 | Original UNet | AttenRes UNet |
|---|---|---|
| 参数量 | 2,554,884 | 2,642,916 (+3.4%) |
| 初始 loss | 0.385 | 0.634 |
| 最终 loss | 0.0674 | 0.0671 |
| 收敛速度 | **更快** | 较慢 |
| 胜出 epoch 数 | **49 / 50** | 1 / 50 |

### 结论

- AttenRes 的 Sigmoid 门控初始化在 0.5 附近，导致残差信号衰减，初始 loss 偏高
- 经过 50 epoch 训练后两者 loss 几乎持平，AttenRes 追上了但未超越
- **Push-T（低维动作空间，2D）任务上，固定残差已经是最优解**，注意力门控的额外参数（+3.4%）未带来增益
- AttenRes 的价值或体现在**高维动作空间、图像输入、多模态任务**等复杂场景

---

## 项目结构

```
real-stanford/
├── diffusion_policy/              ← 核心代码（复现自原仓库）
│   ├── model/diffusion/
│   │   ├── conditional_unet1d.py              ← 原始 1D 条件 UNet
│   │   └── conditional_unet1d_attenres.py     ← AttenRes 改造版
│   ├── dataset/pusht_dataset.py   ← Push-T 数据加载
│   ├── policy/                    ← 策略封装（训练/推理）
│   ├── workspace/                 ← Hydra 训练工作区
│   ├── config/                    ← YAML 配置
│   ├── env/                       ← Gym 环境（Push-T 等）
│   └── common/                    ← 通用工具（ReplayBuffer, Normalizer）
├── data/pusht/                    ← Push-T 数据集（zarr 格式）
├── test_original.py               ← 原始模型单元测试
├── test_attenres.py               ← AttenRes 单元对比测试
├── train.py                       ← 训练主脚本
├── train_gpu.py                   ← GPU 加速训练对比脚本
├── final_demo.py                  ← 一键演示脚本
└── eval.py                        ← 模型评估脚本
```

---

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 12.1+（如需 GPU 训练）
- WSL 或 Linux

### 安装依赖

```bash
pip install torch torchvision einops hydra-core omegaconf diffusers \
    wandb tqdm zarr numcodecs numba scipy gym pymunk pygame
```

### 下载数据集

```bash
mkdir -p data/pusht && cd data/pusht
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
python3 -c "import zipfile; zipfile.ZipFile('pusht.zip').extractall('.')"
cd ../..
```

### 运行测试

```bash
# 原始模型前向测试
python test_original.py

# AttenRes 单元对比
python test_attenres.py

# 完整训练对比（Push-T, 50 epochs, GPU）
python train_gpu.py
```

---

## AttenRes 模块说明

原始残差连接（`conditional_unet1d.py` 第 43-44 行）：

```python
self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) \
    if in_channels != out_channels else nn.Identity()
```

改造后的 AttenRes（`conditional_unet1d_attenres.py`）：

```
Input x ──► project(x) ──────────┐
                                  ├── ⊙ ──► gated residual
main_out ──► AvgPool ──► Conv→ReLU ──► Conv→Sigmoid ──┘
                        (bottleneck)    (per-channel weights)
```

核心变化：通道注意力门控 `σ(W₂·ReLU(W₁·pool(out)))` 替代固定残差，让网络自主学习每个通道的 skip 连接强度。

---

## UNet 架构

条件 UNet 是一个编码器-解码器沙漏结构：

```
输入 (B, 16, 2)
  │   timestep → SinusoidalPosEmb ──┐
  │   obs → global_cond ────────────┤
  │                                  ↓
  │                           global_feature (条件向量)
  │                           注入每个 ResBlock（FiLM 调制）
  ↓
Down [2→256→512→1024]  ← skip connections ──┐
Mid [1024→1024→1024]                         │
Up   [1024→512→256→256] ← cat(skips) ────────┘
  ↓
Final Conv → (B, 16, 2)  ← 预测的噪声
```

每个 ResidualBlock 结构：
```
Conv1dBlock → FiLM调制(条件注入) → Conv1dBlock → + residual_conv(x) → 输出
```

---

## 参考资料

- [Diffusion Policy 论文](https://arxiv.org/abs/2303.04137)
- [原仓库](https://github.com/real-stanford/diffusion_policy)
- [项目主页](https://diffusion-policy.cs.columbia.edu/)

---

## 许可

本项目基于 MIT 许可。原始 Diffusion Policy 代码版权归原作者所有。
