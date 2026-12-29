<p align="center">
  <img src="./media/banner.png" width="100%">
</p>

# learn-diffusion-model-by-building

使用 PyTorch 从零手写 Stable Diffusion 1.5，包含 TAESD 图像编解码器、CLIP 文本编码器与 SD1.5 UNet 去噪网络。去掉工程封装，只保留论文核心原理与代码，训练产出的权重可拆分为 3 个 `.safetensors` 文件，导入 ComfyUI 运行出图。

## 生成效果预览

<p align="center">
  <img src="./media/comfyui_demo.png" width="100%">
</p>

## 目录

- [1. 项目结构与全局流程](#1-项目结构与全局流程)
- [2. 环境配置与训练指南](#2-环境配置与训练指南)
- [3. TAESD](#3-taesd)
- [4. CLIP](#4-clip)
- [5. Diffusion 与 UNet](#5-diffusion-与-unet)
- [6. 导入 ComfyUI 需要的条件](#6-导入-comfyui-需要的条件)
- [7. 参考论文](#7-参考论文)

***

# 1. 项目结构与全局流程

## 目录结构

```text
learn-diffusion-model-by-building/
├── assets/
│   ├── vocab.json
│   └── merges.txt
├── models/
│   ├── __init__.py
│   ├── taesd.py
│   ├── clip.py
│   ├── diffusion.py
│   ├── unet.py
│   └── tokenizer.py
├── train/
│   ├── __init__.py
│   ├── dataset.py
│   ├── train_taesd.py
│   ├── train_clip.py
│   └── train_unet.py
├── scripts/
│   ├── __init__.py
│   ├── prepare_data.py
│   └── export_comfy.py
├── config.py
├── requirements.txt
└── README.md
```

## 模块功能说明

### 模型层：`models/`

1. **`models/taesd.py`**
   轻量级图像自编码器，负责在像素空间 `256 x 256 x 3` 与潜空间 `32 x 32 x 4` 之间完成 8 倍压缩与还原，并内置统计缩放参数对齐 SD1.5 标准。

2. **`models/clip.py`**
   CLIP 文本编码器与对比学习框架。训练阶段通过轻量视觉编码器与文本编码器做图文对比对齐，完成后只保留文本编码器输出 `77 x 768` 的条件特征。

3. **`models/diffusion.py`**
   SD1.5 前向加噪调度器，定义 `1000` 步 scaled linear 噪声表，并实现一步直接加噪到任意时间步的闭式采样。

4. **`models/unet.py`**
   简化版 SD1.5 条件去噪 UNet，整合时间步正余弦嵌入、残差卷积块与图文交叉注意力，在潜空间中根据文本条件预测噪声。

5. **`models/tokenizer.py`**
   纯 Python 手写的 CLIP Byte-level BPE 分词器，读取 `assets/` 下的词表与合并规则，将英文提示词编码为固定长度 `77` 的 token 序列。

### 训练层：`train/`

1. **`train/dataset.py`**
   读取本地预处理好的图片与文本描述，统一缩放为 `256 x 256` 张量并完成文本分词。

2. **`train/train_taesd.py`**
   第一阶段训练脚本。训练 TAESD 重建人脸图像，并在训练结束后统计潜变量分布，校准缩放参数，生成 `checkpoints/taesd.pt`。

3. **`train/train_clip.py`**
   第二阶段训练脚本。用图文对比损失对齐图像与文本语义，训练完成后仅保存文本编码器权重，生成 `checkpoints/clip_text.pt`。

4. **`train/train_unet.py`**
   第三阶段训练脚本。冻结前两阶段训好的 TAESD 与 CLIP，在潜空间中以 15% 的无条件丢弃概率训练 UNet 预测噪声，生成 `checkpoints/unet.pt`。

### 配置与脚本层

1. **`config.py`**
   集中管理全局路径、模型超参数与训练超参数。

2. **`scripts/prepare_data.py`**
   下载并整理 CelebA-HQ 图文数据集，输出 `data/images/` 与 `data/captions.json`。

3. **`scripts/export_comfy.py`**
   校验三份权重的层名是否符合 ComfyUI 规范，转换为 FP16 精度，导出 3 个可直接加载的 `.safetensors` 文件。

***

## 全局执行流程

```text
原始图文数据
  → scripts/prepare_data.py 整理为 256x256 图片与 captions.json
  → train/train_taesd.py 训练图像压缩与重建 → checkpoints/taesd.pt
  → train/train_clip.py 训练图文语义对齐 → checkpoints/clip_text.pt
  → train/train_unet.py 冻结 TAESD 与 CLIP，在潜空间训练条件去噪 → checkpoints/unet.pt
  → scripts/export_comfy.py 校验键名并导出 3 个 FP16 safetensors
  → 放入 ComfyUI 对应目录原生推理出图
```

## 三大模型参数量总览

三个导出模型的精确参数量与 FP16 权重体积如下：

| 模型组件 | 对应权重文件 | 精确参数量 | 参数规模 | FP16 导出体积 |
| :--- | :--- | :---: | :---: | :---: |
| TAESD | `tiny_face_taesd.safetensors` | 2,445,065 | 2.45M | 4.68 MB |
| CLIP Text Encoder | `tiny_face_clip.safetensors` | 123,650,304 | 123.65M | 235.87 MB |
| Minimal SD1.5 UNet | `tiny_face_unet.safetensors` | 107,431,044 | 107.43M | 204.94 MB |
| **合计** | **3 个拆分权重** | **233,526,413** | **0.23B** | **445.49 MB** |

***

# 2. 环境配置与训练指南

## 2.1 环境配置

建议使用 Python 3.10 及以上版本，并安装支持 CUDA 的 PyTorch。安装项目依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括 `torch`、`pillow`、`safetensors`、`datasets`、`pyarrow` 与 `huggingface_hub`。

## 2.2 数据集准备

本项目使用 Hugging Face 上的 `Ryan-sjtu/celebahq-caption` 人脸图文数据集，共 30,000 组数据。运行以下命令自动下载并预处理为 `256 x 256` 的 PNG 图片与 `captions.json`：

```bash
python scripts/prepare_data.py
```

执行完成后会在根目录自动生成：

- `data/images/`：30,000 张 `256 x 256` 人脸图片，命名从 `00000.png` 到 `29999.png`
- `data/captions.json`：图片文件名到英文描述文本的映射表

## 2.3 三阶段训练

三个模型需要按顺序依次训练，因为第三阶段训练 UNet 时会加载并冻结前两阶段生成的权重。所有训练默认开启 CUDA `bfloat16` 混合精度。

### 第一阶段：训练 TAESD

```bash
python train/train_taesd.py
```

- 默认配置：30 轮，batch size 为 32，学习率 `2e-4`
- 训练时间：2.2 小时
- 显存占用：7.2 GB
- 产出权重：`checkpoints/taesd.pt`

### 第二阶段：训练 CLIP 文本编码器

```bash
python train/train_clip.py
```

- 默认配置：25 轮，batch size 为 128，学习率 `5e-5`
- 训练时间：0.5 小时
- 显存占用：10.5 GB
- 产出权重：`checkpoints/clip_text.pt`

### 第三阶段：训练 Minimal SD1.5 UNet

```bash
python train/train_unet.py
```

- 默认配置：150 轮，batch size 为 32，学习率 `5e-5`，无条件文本丢弃概率 `0.15`
- 训练时间：16 小时
- 显存占用：17.8 GB
- 产出权重：`checkpoints/unet.pt`

## 2.4 导出并导入 ComfyUI

三个阶段全部训练完成后，运行导出脚本：

```bash
python scripts/export_comfy.py
```

脚本会在 `checkpoints/comfy_export/` 下生成 3 个 FP16 精度的 `.safetensors` 文件。将它们分别复制到 ComfyUI 的对应模型目录，并使用对应的官方基础节点加载即可出图：

| 导出文件 | 放入 ComfyUI 目录 | ComfyUI 加载节点与关键设置 |
| :--- | :--- | :--- |
| `tiny_face_unet.safetensors` | `ComfyUI/models/diffusion_models/` | `Load Diffusion Model` |
| `tiny_face_clip.safetensors` | `ComfyUI/models/clip/` | `Load CLIP`，`type` 选择 `stable_diffusion` |
| `tiny_face_taesd.safetensors` | `ComfyUI/models/vae/` | `Load VAE` |

> 推理画幅建议设为 `256 x 256`，与训练分辨率保持一致。

<p align="center">
  <img src="./media/comfyui_workflow.png" width="100%">
</p>

***

# 3. TAESD

在 Stable Diffusion 对应的 Latent Diffusion Models 论文中，作者提出了一个核心思想：**不要直接在高分辨率像素空间里做扩散去噪，而是先把图像压缩到低维潜空间，去噪完成后再解码回像素空间**。

以本项目 `256 x 256` 的 RGB 人脸图为例：
- 像素空间张量形状为 `[B, 3, 256, 256]`，单张图片包含 $3 \times 256 \times 256 = 196{,}608$ 个数值。
- 经过 TAESD 8 倍空间压缩后，潜空间张量形状为 `[B, 4, 32, 32]`，单张图片仅包含 $4 \times 32 \times 32 = 4{,}096$ 个数值。

数据量直接压缩了 **48 倍**。更重要的是，UNet 中自注意力的计算复杂度与空间像素数的平方成正比，将边长从 256 降到 32 后，单层注意力计算量可降低 $64^2 = 4096$ 倍。

原版 SD1.5 使用的 KL-VAE 参数量高达约 83M，还包含概率采样与自注意力层，从零训练成本较高。本项目采用社区广泛使用的轻量替代结构 **TAESD**，即 Tiny AutoEncoder for Stable Diffusion，全网络由纯卷积残差块构成，参数量仅 2.45M，既方便单卡从零快速训练，又能被 ComfyUI 的 `Load VAE` 节点原生识别加载。

## models/taesd.py

### 3.1 conv3x3：基础二维卷积封装

二维卷积输出特征图的空间尺寸公式为：

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$

#### 符号定义

1. $H_{\text{in}}, W_{\text{in}}$：输入特征图的高和宽。
2. $k$：卷积核尺寸 `kernel_size`，这里固定为 $3$。
3. $p$：特征图四周补零圈数 `padding`，这里固定为 $1$。
4. $s$：卷积核滑动步长 `stride`，默认为 $1$。

代入 $k = 3, p = 1$ 可得两个高频场景：
- 当步长 $s = 1$ 时， $H_{\text{out}} = H_{\text{in}}$ ，特征图尺寸**严格保持不变**，用于纯特征提取。
- 当步长 $s = 2$ 且 $H_{\text{in}}$ 为偶数时， $H_{\text{out}} = H_{\text{in}} / 2$ ，刚好完成一次 **2 倍空间下采样**。

#### 代码实现

```python
def conv3x3(in_channels: int, out_channels: int, **kwargs):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, **kwargs)
```

#### 代码解析

```python
nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, **kwargs)
```

- `in_channels` 与 `out_channels`：指定输入与输出的通道数，输入张量形状为 `[B, in_channels, H, W]`，输出为 `[B, out_channels, H_out, W_out]`。其中 `B` 为 batch size，即每批图像数量。
- `kernel_size=3, padding=1`：统一采用 $3 \times 3$ 卷积核配 1 圈补零，这是现代卷积网络最经典的配置，既能捕捉局部邻域纹理，又方便精确控制分辨率。
- `**kwargs`：把调用方额外传入的关键字参数原样转发给 `nn.Conv2d`，例如编码器下采样时传入 `stride=2, bias=False`，解码器上采样后传入 `bias=False`。

---

### 3.2 Clamp：平滑软限幅

$$
\text{Clamp}(x) = 3 \cdot \tanh\!\left(\frac{x}{3}\right) = 3 \cdot \frac{e^{x/3} - e^{-x/3}}{e^{x/3} + e^{-x/3}}
$$

#### 数学解释

TAESD 解码器的第一层就是 `Clamp`，它的职责是把送入解码器的潜变量数值平稳地限制在开区间 $(-3, 3)$ 内：

1. **贴合标准正态分布区间**：潜变量在理想状态下服从标准正态分布 $\mathcal{N}(0, 1)$，约 99.7% 的正常数值都落在 $[-3, 3]$ 之内。
2. **正常区间近似恒等**：根据泰勒展开，当 $|u|$ 较小时 $\tanh(u) \approx u$。因此当潜变量数值正常时，有 $3\tanh(x/3) \approx x$，几乎不会扭曲原有特征。
3. **极端离群值平滑截断**：推理阶段 UNet 偶尔会在局部生成偏大的潜变量噪点，当 $|x| \gg 3$ 时输出平滑趋近于 $\pm 3$，避免解码画面出现刺眼色块或数值溢出。
4. **为什么不用硬截断 `torch.clamp(x, -3, 3)`**：硬截断在 $|x| > 3$ 处导数直接为 $0$，反向传播时梯度会彻底断流。而软限幅对输入 $x$ 求导可得：

$$
\frac{d}{dx}\left(3 \cdot \tanh\!\left(\frac{x}{3}\right)\right) = 1 - \tanh^2\!\left(\frac{x}{3}\right) > 0
$$

它在整个实数域上处处平滑且导数恒正，极端值依然保留微弱梯度，训练更稳定。

#### 代码实现

```python
class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0
```

#### 代码解析

```python
return torch.tanh(x / 3.0) * 3.0
```

- 逐元素运算，不改变张量形状，输入 `[B, 4, 32, 32]`，输出仍为 `[B, 4, 32, 32]`。
- 不含任何可学习参数，推理与训练行为完全一致。

---

### 3.3 Block：残差卷积块

`Block` 是 TAESD 编解码器中重复堆叠的基本积木，灵感来自 ResNet 残差网络。与标准 ResNet 每个块 2 层卷积不同，TAESD 在主分支中连续堆叠了 **3 层 $3 \times 3$ 卷积**，单个块的感受野更大，同时配合跳跃连接缓解深层网络的梯度消失问题。

$$
\mathcal{F}(x) = \text{Conv}_3\Big(\text{ReLU}\big(\text{Conv}_2(\text{ReLU}(\text{Conv}_1(x)))\big)\Big)
$$

$$
y = \text{ReLU}\big(\mathcal{F}(x) + \mathcal{S}(x)\big)
$$

#### 符号定义

1. $x$：输入特征图，形状为 `[B, in_channels, H, W]`。
2. $\mathcal{F}(x)$：主分支，由 3 层 $3 \times 3$ 卷积和 2 个 ReLU 激活组成，负责学习输入特征的残差修正量。
3. $\mathcal{S}(x)$：跳跃连接分支。当输入与输出通道数相等时，$\mathcal{S}(x) = x$ 为恒等映射；当通道数不等时，$\mathcal{S}(x) = W_{1\times 1} * x$ 通过 $1 \times 1$ 卷积调整通道维度。
4. $y$：主分支与跳跃分支逐元素相加后再经 ReLU 激活的输出，形状为 `[B, out_channels, H, W]`。

#### 代码实现

```python
class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            conv3x3(in_channels, out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
        )
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))
```

#### 代码解析

```python
self.conv = nn.Sequential(
    conv3x3(in_channels, out_channels),
    nn.ReLU(),
    conv3x3(out_channels, out_channels),
    nn.ReLU(),
    conv3x3(out_channels, out_channels),
)
```

- `nn.Sequential` 将 5 个子层按顺序封装成一个整体，前向传播时数据依次流过。
- 第一层卷积负责把通道数从 `in_channels` 变换到 `out_channels`，后两层在 `out_channels` 维度上继续提炼空间特征。
- **为什么最后一层 `conv3x3` 后面不立刻接 ReLU**：如果先过 ReLU，主分支输出全部变为非负数，只能对原特征做「正向叠加」而无法做「负向削减」。保留原始正负号与跳跃分支相加，再由 `self.fuse` 统一激活，表达能力更强。

```python
self.skip = (
    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
    if in_channels != out_channels
    else nn.Identity()
)
```

- 残差相加要求两个张量形状完全一致。
- 若通道数相同，使用 `nn.Identity()` 原样直通，零额外参数，零计算开销。
- 若通道数不同，使用无偏置的 $1 \times 1$ 卷积在每个像素位置上做通道线性投影，高宽 $H, W$ 保持不变，仅把通道数对齐为 `out_channels`。在当前配置中，编解码器内部所有 `Block` 均为 `Block(64, 64)`，因此实际走的是恒等直通，保留该判断是为了严格对齐官方 TAESD 结构。

#### 前向传播解析

```python
def forward(self, x):
    return self.fuse(self.conv(x) + self.skip(x))
```

执行流程：
1. 输入 `x` 形状为 `[B, C_in, H, W]`，同时送入主分支 `self.conv(x)` 与跳跃分支 `self.skip(x)`。
2. 两条分支的输出形状均为 `[B, C_out, H, W]`，执行逐元素相加。
3. 通过 `self.fuse`，即 `nn.ReLU()`，将负值置零后输出，形状保持 `[B, C_out, H, W]`。

