# learn-diffusion-model-by-building

纯 PyTorch 从零手写并从零训练的极简版 Stable Diffusion 1.5，包含 TAESD 图像编解码器、CLIP 文本编码器与极简 SD1.5 UNet 去噪网络。全程不依赖 `diffusers` 与 `transformers`，不使用任何预训练权重，也不堆砌 EMA、学习率调度器、数据增强或梯度裁剪等工程技巧，只保留扩散模型最核心的论文原理与极简代码。

训练产出的权重可拆分为 3 个 FP16 精度的 `.safetensors` 文件，**无需任何自定义节点即可原生导入 ComfyUI 出图**。

- 开源权重与 ComfyUI 工作流：[yangjingyuan/TinyDiffusionModel · Hugging Face](https://huggingface.co/yangjingyuan/TinyDiffusionModel)
- 姊妹项目：[Yangjingyuan-HK/learn-llm-by-building](https://github.com/Yangjingyuan-HK/learn-llm-by-building)

## 生成效果展示

以下 5 张图片均由本项目纯从零训练的 3 个模型权重在原生 ComfyUI 中直接生成，分辨率 `256 x 256`：

| <img src="./media/sample_1.png" width="180"> | <img src="./media/sample_2.png" width="180"> | <img src="./media/sample_3.png" width="180"> | <img src="./media/sample_4.png" width="180"> | <img src="./media/sample_5.png" width="180"> |
| :---: | :---: | :---: | :---: | :---: |
| *a smiling young woman with long blond hair* | *a woman with red lipstick and long black hair* | *a smiling woman wearing glasses* | *a man with a beard and a smile* | *a young man with a suit and tie* |

### 原生 ComfyUI 工作流

零自定义节点，直接使用官方基础加载器拆分加载 UNet、CLIP 与 VAE：

<p align="center">
  <img src="./media/comfyui_workflow.jpg" width="100%">
</p>

## 目录

- [1. 项目结构与全局流程](#1-项目结构与全局流程)
- [2. 快速体验与从零训练](#2-快速体验与从零训练)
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
├── media/
│   ├── comfyui_workflow.jpg
│   ├── sample_1.png
│   ├── sample_2.png
│   ├── sample_3.png
│   ├── sample_4.png
│   ├── sample_5.png
│   ├── taesd_arch.png
│   └── taesd_block.png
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
   轻量级图像自编码器，负责在 `256 x 256 x 3` 像素空间与 `32 x 32 x 4` 潜空间之间完成 8 倍压缩与还原，并内置统计缩放参数对齐 SD1.5 标准。

2. **`models/clip.py`**
   CLIP 文本编码器与图文对比学习框架。训练阶段借助轻量视觉编码器对齐图文语义，训练完成后仅保留文本编码器输出 `77 x 768` 的文本条件特征。

3. **`models/diffusion.py`**
   SD1.5 前向加噪调度器，定义 `1000` 步 scaled linear 噪声表，并实现一步直接加噪到任意时间步的闭式采样。

4. **`models/unet.py`**
   极简版 SD1.5 条件去噪 UNet，整合时间步正余弦嵌入、残差卷积块与图文交叉注意力，在潜空间中依据文本条件预测噪声。

5. **`models/tokenizer.py`**
   纯 Python 手写的 CLIP Byte-level BPE 分词器，读取 `assets/` 下的词表与合并规则，将英文提示词编码为固定长度 `77` 的 token 序列。

### 训练层：`train/`

1. **`train/dataset.py`**
   读取本地预处理好的人脸图片与英文描述，统一缩放为 `256 x 256` 张量并完成文本分词。

2. **`train/train_taesd.py`**
   第一阶段训练脚本。训练 TAESD 重建人脸图像，并在训练结束后统计潜变量分布，校准缩放参数，生成 `checkpoints/taesd.pt`。

3. **`train/train_clip.py`**
   第二阶段训练脚本。使用图文对比损失对齐图像与文本语义，训练完成后仅保存文本编码器权重，生成 `checkpoints/clip_text.pt`。

4. **`train/train_unet.py`**
   第三阶段训练脚本。冻结前两阶段训好的 TAESD 与 CLIP，在潜空间中以 15% 的无条件丢弃概率训练 UNet 预测噪声，生成 `checkpoints/unet.pt`。

### 配置与脚本层

1. **`config.py`**
   集中管理全局路径、模型结构参数与三阶段训练超参数。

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

## 三大模块的协作关系

TAESD、CLIP 与 UNet 在**训练阶段**和**文生图推理阶段**扮演着截然不同的协作角色，从这两个视角可以清晰看懂三者如何衔接。

### 视角一：训练阶段的三阶段协作

三个模块按依赖顺序依次训练，前两阶段分别打好图像压缩与文本理解的基础，第三阶段将二者冻结并汇聚到 UNet 中完成联合条件去噪训练：

```text
第一阶段 TAESD 独立训练：建立像素空间与潜空间的双向翻译规则
  真实人脸图 [B, 3, 256, 256]
    ──▶ TAESD.encode_raw ──▶ 潜变量 [B, 4, 32, 32] ──▶ TAESD.decode_raw ──▶ 重建图 [B, 3, 256, 256]
    目标：让重建图逼近原图并使潜变量分布趋近标准正态分布，训完后校准 vae_scale 与 vae_shift

第二阶段 CLIP 独立训练：对齐图像与英文描述的语义空间
  真实人脸图 [B, 3, 256, 256] ──▶ VisionEncoder ──▶ 图像向量 [B, 768] ──┐
                                                                        ├──▶ 对比学习损失 InfoNCE
  英文描述文本                ──▶ CLIPTextModel ──▶ 文本向量 [B, 768] ──┘
    训练结束后丢弃 VisionEncoder，仅保存 CLIPTextModel

第三阶段 UNet 条件去噪训练：冻结前序模块，在潜空间中学习听懂文字并去噪
  真实人脸图 [B, 3, 256, 256] ──▶ 冻结 TAESD.encode ──▶ 干净潜变量 [B, 4, 32, 32]
                                                               │ + 随机高斯噪声
                                                               ▼
                                                      加噪潜变量 [B, 4, 32, 32] ──┐
                                                                                 ├──▶ UNet 预测噪声
  英文描述文本                ──▶ 冻结 CLIPTextModel ──▶ 文本条件 [B, 77, 768] ───┘
```

### 视角二：ComfyUI 文生图推理阶段的数据流

纯文生图推理的输入只有文字，没有输入图片，因此 **TAESD 的编码器 `encode` 在文生图推理中并不参与计算**，推理链路从潜空间的随机噪声直接出发，最后由 **TAESD 的解码器 `decode`** 将结果还原为可见照片：

```text
英文提示词 ──▶ CLIPTextModel ──▶ 文本条件特征 [1, 77, 768]
                                         │ 通过交叉注意力引导画面语义
                                         ▼
空 Latent 噪声 [1, 4, 32, 32] ──▶ UNet 在 KSampler 中循环去噪 30 步 ──▶ 干净潜变量 [1, 4, 32, 32]
  凭空采样的纯随机高斯噪声                                                 4 通道抽象压缩特征，无法直接显示
                                                                                  │
                                                                                  ▼
                                                                            TAESD.decode
                                                                            8 倍上采样还原像素
                                                                                  │
                                                                                  ▼
                                                                     最终 RGB 人脸图像 [1, 3, 256, 256]
```

三大核心的职责分工由此完全解耦：
- **CLIP**：负责把自然语言提示词翻译成 `[B, 77, 768]` 语义特征序列，指导画面该生成什么内容。
- **TAESD**：负责像素级压缩与重建的底层工作。其中 `encode` 主要在第三阶段训练 UNet 时把真实照片批量压缩为潜空间教材，同时支持 ComfyUI 图生图工作流；`decode` 在文生图推理的最后一步把 UNet 画出的潜变量冲印为清晰 RGB 图像。
- **UNet**：彻底摆脱逐像素绘制的高昂计算开销，专注在 `32 x 32 x 4` 极小潜空间中依据文本条件去噪，勾勒人脸五官、发型、表情等高层语义结构。

## 三大模型参数量与训练总览

所有三个模块均基于 `Ryan-sjtu/celebahq-caption` 的 30,000 组 `256 x 256` 人脸图文对从零训练，导出为 FP16 精度，总体积约 `445.5 MB`：

| 模型组件 | 对应权重文件 | 精确参数量 | 参数规模 | FP16 体积 | 核心结构与训练摘要 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| TAESD | `tiny_face_taesd.safetensors` | 2,445,065 | 2.45M | 4.68 MB | 8 倍空间压缩，潜空间 `4 x 32 x 32`，对齐 `0.18215` 缩放协议；30 轮，batch size 32，Adam `lr=2e-4` |
| CLIP Text Encoder | `tiny_face_clip.safetensors` | 123,650,304 | 123.65M | 235.87 MB | 12 层 Transformer，隐藏维度 768，12 注意力头，QuickGELU，词表 49408，最大长度 77；25 轮 InfoNCE，batch size 128，Adam `lr=5e-5` |
| Minimal SD1.5 UNet | `tiny_face_unet.safetensors` | 107,431,044 | 107.43M | 204.94 MB | 基础通道 320，通道倍增 `1` 与 `2`，每层 1 个残差块，8 头自注意力与交叉注意力；150 轮，batch size 32，Adam `lr=5e-5`，CFG 丢弃率 `0.15`，最终 MSE loss `0.0398` |
| **合计** | **3 个拆分权重** | **233,526,413** | **0.23B** | **445.49 MB** | **全量从零训练，无预训练权重** |

***

# 2. 快速体验与从零训练

## 2.1 直接在 ComfyUI 中体验开源权重

如果不想从零训练，可以直接使用已发布在 Hugging Face 的成品权重：[yangjingyuan/TinyDiffusionModel](https://huggingface.co/yangjingyuan/TinyDiffusionModel)。

### 方式一：工作流一键导入，推荐

1. 从 Hugging Face 仓库下载工作流文件 `TinyDiffusionModel.json`。
2. 直接拖入 ComfyUI 画布，ComfyUI 会自动检测到缺失的 3 个模型权重并提供一键下载弹窗。

### 方式二：手动放置权重文件

从 Hugging Face 下载 3 个 `.safetensors` 文件，放入 ComfyUI 对应目录：

| 权重文件 | 放入 ComfyUI 目录 | ComfyUI 加载节点与关键设置 |
| :--- | :--- | :--- |
| `tiny_face_unet.safetensors` | `ComfyUI/models/diffusion_models/` | `Load Diffusion Model`，`weight_dtype` 保持 `default` |
| `tiny_face_clip.safetensors` | `ComfyUI/models/text_encoders/`，旧版 ComfyUI 为 `ComfyUI/models/clip/` | `Load CLIP`，`type` 选择 `stable_diffusion` |
| `tiny_face_taesd.safetensors` | `ComfyUI/models/vae/` | `Load VAE` |

### 推荐推理参数

- **Empty Latent Image**：宽 `256`，高 `256`，与训练分辨率保持一致
- **KSampler**：`steps = 30`，`cfg = 4.0 ~ 6.0`，工作流默认 `5.0`，采样器 `euler`，调度器 `normal`，负面提示词留空 `""`
- **提示词风格**：使用贴合 CelebA-HQ 标注风格的简洁英文人脸描述，例如：
  - `a smiling young woman with long blond hair`
  - `a man with glasses and a beard`
  - `a young woman with short black hair wearing earrings`

> 适用范围与协议说明：开源权重仅在 CelebA-HQ 的 30,000 张 `256 x 256` 对齐人脸数据上从零训练，主要用于原理教学与实验验证，权重遵循 **CC BY-NC 4.0** 协议，仅限学习与非商业研究使用。

## 2.2 环境配置

建议使用 Python 3.10 及以上版本，并安装支持 CUDA 的 PyTorch。安装项目依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括 `torch`、`pillow`、`safetensors`、`datasets`、`pyarrow` 与 `huggingface_hub`。

## 2.3 数据集准备

本项目使用 Hugging Face 上的 [Ryan-sjtu/celebahq-caption](https://huggingface.co/datasets/Ryan-sjtu/celebahq-caption) 人脸图文数据集，共 30,000 组样本。运行以下命令自动下载并预处理为 `256 x 256` 的 PNG 图片与 `captions.json`：

```bash
python scripts/prepare_data.py
```

执行完成后会在根目录生成：

- `data/images/`：30,000 张 `256 x 256` 人脸图片，命名从 `00000.png` 到 `29999.png`
- `data/captions.json`：图片文件名到英文描述文本的映射表

## 2.4 三阶段从零训练

三个模型需要严格按顺序训练，因为第三阶段训练 UNet 时会加载并冻结前两阶段生成的权重。所有训练默认开启 CUDA `bfloat16` 混合精度。

### 第一阶段：训练 TAESD

```bash
python train/train_taesd.py
```

- 默认配置：30 轮，batch size 为 32，学习率 `2e-4`
- 产出权重：`checkpoints/taesd.pt`

### 第二阶段：训练 CLIP 文本编码器

```bash
python train/train_clip.py
```

- 默认配置：25 轮，batch size 为 128，学习率 `5e-5`
- 产出权重：`checkpoints/clip_text.pt`

### 第三阶段：训练 Minimal SD1.5 UNet

```bash
python train/train_unet.py
```

- 默认配置：150 轮，batch size 为 32，学习率 `5e-5`，CFG 无条件文本丢弃概率 `0.15`，实测最终 MSE loss `0.0398`
- 产出权重：`checkpoints/unet.pt`

## 2.5 导出 ComfyUI 权重

三个阶段全部训练完成后，运行导出脚本：

```bash
python scripts/export_comfy.py
```

脚本会在 `checkpoints/comfy_export/` 下生成 `tiny_face_unet.safetensors`、`tiny_face_clip.safetensors` 与 `tiny_face_taesd.safetensors` 三个 FP16 权重文件，按上文 2.1 节的目录表放入 ComfyUI 即可推理。

***

# 3. TAESD

在 Stable Diffusion 对应的 Latent Diffusion Models 论文中，作者提出了一个核心思想：**不要直接在高分辨率像素空间里做扩散去噪，而是先把图像压缩到低维潜空间，去噪完成后再解码回像素空间**。

以本项目 `256 x 256` 的 RGB 人脸图为例：
- 像素空间张量形状为 `[B, 3, 256, 256]`，其中 3 个通道对应红、绿、蓝即 RGB 三原色，单张图片包含 $3 \times 256 \times 256 = 196{,}608$ 个数值。
- 经过 TAESD 8 倍空间压缩后，潜空间张量形状为 `[B, 4, 32, 32]`，单张图片仅包含 $4 \times 32 \times 32 = 4{,}096$ 个数值。

压缩后的 4 个通道并非带透明度的 RGBA，也没有人为预设的固定语义，而是神经网络通过端到端重建训练自动学出的 4 维抽象压缩特征：编码器将原图每块 `8 x 8 x 3 = 192` 个像素数值浓缩至潜空间单个坐标上的 4 个浮点数中，把亮度、色调与局部纹理编码在一起，供解码器无损还原。

引入潜空间带来两重决定性收益：数据量直接压缩了 **48 倍**；同时 UNet 内部自注意力的计算复杂度与空间像素数的平方成正比，将特征图边长从 256 降到 32 后，单层注意力计算量可降低 $64^2 = 4096$ 倍，使消费级显卡从零训练成为可能。

原版 SD1.5 使用的 KL-VAE 参数量高达约 83M，还包含概率采样与自注意力层，从零训练成本较高。本项目采用社区广泛使用的轻量替代结构 **TAESD**，即 Tiny AutoEncoder for Stable Diffusion，全网络由纯卷积残差块构成，参数量仅 2.45M，既方便单卡从零快速训练，又能被 ComfyUI 的 `Load VAE` 节点原生识别加载。

<p align="center">
  <img src="./media/taesd_arch.png" width="100%">
</p>

## models/taesd.py

### 3.1 conv3x3：基础二维卷积封装

图像特征在 PyTorch 中以四维张量 `[B, C, H, W]` 表示，其中 `B` 为批次样本数，`C` 为通道数即特征层的厚度，`H` 与 `W` 为特征图的空间高度和宽度。二维卷积操作输出特征图的空间尺寸公式为：

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$

#### 符号定义

1. $H_{\text{in}}, W_{\text{in}}$：输入特征图的空间高和宽，代表像素网格的行数与列数，而非通道数。
2. $k$：卷积核滑动窗口尺寸 `kernel_size`，这里固定为 $3$。
3. $p$：特征图四周补零圈数 `padding`，这里固定为 $1$。
4. $s$：卷积核每次滑动的步长 `stride`，默认为 $1$。
5. $\lfloor \cdot \rfloor$：向下取整符号，运算结果直接舍去小数部分。

代入 $k = 3, p = 1$ 可得两个高频场景：
- 当步长 $s = 1$ 时，$H_{\text{out}} = \lfloor H_{\text{in}} - 1 \rfloor + 1 = H_{\text{in}}$，特征图空间尺寸**严格保持不变**，用于纯特征提取。
- 当步长 $s = 2$ 且 $H_{\text{in}}$ 为偶数时，公式化为 $\lfloor (H_{\text{in}} - 1) / 2 \rfloor + 1$。以 $H_{\text{in}} = 256$ 为例，先得 $\lfloor 255 / 2 \rfloor + 1 = \lfloor 127.5 \rfloor + 1 = 127 + 1 = 128$，向下取整恰好消去小数部分 $0.5$，实现精确的 **2 倍空间下采样**。

#### 卷积改变通道数与不依赖输入高宽的原理

1. **卷积不写死 $H_{\text{in}}, W_{\text{in}}$ 的原因**：二维卷积核是一个在整张特征图上共享权重的滑动窗口。只要确定窗口尺寸 `kernel_size`、输入通道数 `in_channels` 与输出通道数 `out_channels`，同一组权重就能在 `256 x 256`、`128 x 128` 乃至任意高宽的特征图上从左上角滑动计算到右下角，因此 `nn.Conv2d` 的初始化参数中不需要指定空间尺寸。
2. **卷积改变通道数的机制**：单个 $3 \times 3$ 卷积核实际上是一个形状为 `[in_channels, 3, 3]` 的三维立体滤波器。每滑动到一个空间位置，它同时覆盖输入张量的全部 `in_channels` 层，将 $C_{\text{in}} \times 3 \times 3$ 个乘积累加并加上偏置，汇总为单个输出数值，滑完全图后产出 **1 张** 新的二维特征图。配备 `out_channels` 个相互独立的立体滤波器并行扫描，并将产出的 `out_channels` 张特征图沿通道维堆叠，输出张量的通道数即变为 `out_channels`。因此 `nn.Conv2d` 内部权重张量的真实形状为 `[out_channels, in_channels, 3, 3]`：
   - `conv3x3(3, 64)` 使用 64 个形状为 `[3, 3, 3]` 的滤波器，将 3 通道 RGB 图像拓展为 64 通道特征图。
   - `conv3x3(64, 4)` 使用 4 个形状为 `[64, 3, 3]` 的滤波器，将 64 通道特征图压缩为 4 通道潜变量。

#### 代码实现

```python
def conv3x3(in_channels: int, out_channels: int, **kwargs):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, **kwargs)
```

#### 代码解析

```python
nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, **kwargs)
```

- `in_channels` 与 `out_channels`：指定输入与输出的通道厚度，张量形状由 `[B, in_channels, H, W]` 变换为 `[B, out_channels, H_out, W_out]`。
- `kernel_size=3, padding=1`：统一采用 $3 \times 3$ 卷积核配 1 圈补零，既能捕捉局部邻域纹理，又方便按步长精确控制分辨率。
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
4. **相比硬截断 `torch.clamp(x, -3, 3)` 的梯度优势**：神经网络训练包含两步核心操作——反向传播 `loss.backward()` 沿微积分链式法则逐层计算损失 $\mathcal{L}$ 对每个可学习权重 $w$ 的偏导数即梯度 $\frac{\partial \mathcal{L}}{\partial w}$，随后优化器 `optimizer.step()` 沿负梯度方向按 $w_{\text{新}} = w_{\text{旧}} - \eta \cdot \frac{\partial \mathcal{L}}{\partial w}$ 更新参数。像 `Clamp`、`ReLU`、`Upsample` 这类算子自身不含可学习权重，不会发生参数更新，但反向传播的梯度必须穿过它们传回前置的编码器卷积层。硬截断在 $|x| > 3$ 处导数为 $0$，会使链式法则乘积直接归零、阻断上游编码器的梯度回传；而软限幅对输入 $x$ 求导可得：

$$
\frac{d}{dx}\left(3 \cdot \tanh\!\left(\frac{x}{3}\right)\right) = 1 - \tanh^2\!\left(\frac{x}{3}\right) > 0
$$

它在整个实数域上处处平滑且导数恒正，极端值依然保留微弱梯度，保证端到端训练的梯度畅通。

#### 代码实现

```python
class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0
```

#### 代码解析

```python
class Clamp(nn.Module):
```

- 将这行纯数学变换封装为继承自 `nn.Module` 的类而非普通函数，使其可以直接作为子模块放入下文解码器的 `nn.Sequential` 流水线容器中。

```python
return torch.tanh(x / 3.0) * 3.0
```

- 逐元素运算，不改变张量形状，输入 `[B, 4, 32, 32]`，输出仍为 `[B, 4, 32, 32]`。
- 不含任何可学习参数，推理与训练行为完全一致。

---

### 3.3 Block：残差卷积块

`Block` 是 TAESD 编解码器中重复堆叠的基本积木，源自 ResNet 残差网络思想。与标准 ResNet 每个块 2 层卷积不同，TAESD 在主分支中串行堆叠了 **3 层 $3 \times 3$ 卷积**，数据依次穿过 3 次 $3 \times 3$ 卷积核计算以扩大单个块的感受野，同时在末端引入残差连接缓解深层网络的梯度消失问题。

<p align="center">
  <img src="./media/taesd_block.png" width="85%">
</p>

$$
\mathcal{F}(x) = \text{Conv}_{3\times 3}^{(3)}\Big(\text{ReLU}\big(\text{Conv}_{3\times 3}^{(2)}(\text{ReLU}(\text{Conv}_{3\times 3}^{(1)}(x)))\big)\Big)
$$

$$
y = \text{ReLU}\big(\mathcal{F}(x) + \mathcal{S}(x)\big)
$$

#### 符号定义

1. $x$：输入特征图，形状为 `[B, in_channels, H, W]`。
2. $\mathcal{F}(x)$：主分支，由 3 层串行的 $3 \times 3$ 卷积 $\text{Conv}_{3\times 3}^{(1)}, \text{Conv}_{3\times 3}^{(2)}, \text{Conv}_{3\times 3}^{(3)}$ 与 2 个 ReLU 激活组成，负责学习输入特征的残差修正量。
3. $\mathcal{S}(x)$：跳跃连接分支。当输入与输出通道数相等时，$\mathcal{S}(x) = x$ 为恒等映射，将原始输入直通送到终点；当通道数不等时，$\mathcal{S}(x) = W_{1\times 1} * x$ 通过 $1 \times 1$ 卷积调整通道维度。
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

PyTorch 官方对 `nn.Sequential` 的定义为：

```python
class torch.nn.Sequential(*args: Module)
class torch.nn.Sequential(arg: OrderedDict[str, Module])
```

- `nn.Sequential` 是一个顺序容器类，括号内按执行先后顺序传入任意多个继承自 `nn.Module` 的单输入单输出层对象，例如内置层 `nn.Conv2d`、`nn.ReLU()`、自定义模块 `Clamp()` 与 `Block()`，以及返回层对象的封装函数调用 `conv3x3(...)`；普通纯函数如 `F.relu` 或 `torch.tanh` 不是 `nn.Module` 子类，无法直接放入。
- `self.conv` 是 `Block` 类的实例属性，在 `__init__` 中把这 5 个层对象按 `"0", "1", "2", "3", "4"` 依次注册打包。调用 `self.conv(x)` 时，容器内部循环执行 `for module in self: x = module(x)`，将上一层的输出自动送入下一层，按顺序穿过全部 5 层。
- 第一层卷积负责把通道数从 `in_channels` 变换到 `out_channels`，后两层在 `out_channels` 维度上继续提炼空间特征。
- **最后一层卷积后延迟激活的设计**：如果最后一层 `conv3x3` 后面立刻接 ReLU，主分支输出会全部变为非负数，只能对原特征做「正向叠加」而无法做「负向削减」。保留原始正负号与跳跃分支相加，再由 `self.fuse` 统一激活，表达能力更强。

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

`self.conv(x) + self.skip(x)` 即 ResNet 的**残差连接**：输入 `x` 在入口处分叉为两条支路，主路经 3 层卷积学习特征增量 $\mathcal{F}(x)$，跳跃支路将原始特征直通送到终点并与主路相加。这种设计使网络无需从零重新拟合完整特征图，只需学习相对原输入的细微修正，同时在反向传播时为梯度提供直达浅层的无损通路。

执行流程：
1. 输入 `x` 形状为 `[B, C_in, H, W]`，同时送入主分支 `self.conv(x)` 与跳跃分支 `self.skip(x)`。
2. 两条分支的输出形状均为 `[B, C_out, H, W]`，执行逐元素相加。
3. 通过 `self.fuse`，即 `nn.ReLU()`，将负值置零后输出，形状保持 `[B, C_out, H, W]`。

---

### 3.4 build_taesd_encoder 与 build_taesd_decoder：对称编解码器

在 3.1 至 3.3 节定义好基础零件 `conv3x3`、`Clamp` 与标准积木 `Block` 之后，这两个工厂函数借助 `nn.Sequential` 将它们按顺序串联，组装成完整的编码器与解码器两大部件。

#### 结构设计思路

1. **对称的 8 倍空间缩放**：编码器连续做 3 次 2 倍下采样，总缩放倍率为 $2^3 = 8$，将 `256 x 256` 图像压缩到 `32 x 32`；解码器连续做 3 次 2 倍上采样，精准还原回 `256 x 256`。
2. **全程固定 64 通道宽度**：标准 SD VAE 通道数会一路翻倍至 128、256、512，参数量超过 80M。TAESD 全程保持 64 通道宽度，靠连续堆叠 3 个三层卷积 `Block` 补偿表达能力，从而将参数量压到 2.45M。
3. **采用 `Upsample + conv3x3` 替代转置卷积 `ConvTranspose2d` 的原因**：经典论文 Deconvolution and Checkerboard Artifacts 指出，转置卷积在卷积核尺寸与步长不整除时容易产生重叠不均，在生成图像表面留下规则网格状的棋盘伪影。先用最近邻插值 `nn.Upsample(scale_factor=2)` 将高宽放大 2 倍，再接标准 `conv3x3` 平滑融合局部像素，能有效消除棋盘效应。

#### 代码实现

```python
def build_taesd_encoder(latent_channels: int = 4):
    return nn.Sequential(
        conv3x3(3, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, latent_channels),
    )


def build_taesd_decoder(latent_channels: int = 4):
    return nn.Sequential(
        Clamp(),
        conv3x3(latent_channels, 64),
        nn.ReLU(),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        conv3x3(64, 3),
    )
```

#### 张量维度流转表

以单批 `256 x 256` RGB 图像输入为例，完整编解码尺寸变化如下：

| 阶段 | 子层索引与操作 | 输出张量形状 | 说明 |
| :--- | :--- | :--- | :--- |
| 编码入口 | `0`：`conv3x3(3, 64)` + `1`：`Block` | `[B, 64, 256, 256]` | 像素升维至 64 通道 |
| 第 1 次下采样 | `2`：`conv3x3(..., stride=2)` + `3~5`：3 个 `Block` | `[B, 64, 128, 128]` | 分辨率减半，提取中尺度特征 |
| 第 2 次下采样 | `6`：`conv3x3(..., stride=2)` + `7~9`：3 个 `Block` | `[B, 64, 64, 64]` | 分辨率再减半 |
| 第 3 次下采样 | `10`：`conv3x3(..., stride=2)` + `11~13`：3 个 `Block` | `[B, 64, 32, 32]` | 达到 8 倍空间压缩 |
| 编码输出 | `14`：`conv3x3(64, 4)` | `[B, 4, 32, 32]` | 投影为 4 通道潜变量 |
| 解码入口 | `0`：`Clamp()` + `1`：`conv3x3(4, 64)` + `2`：`ReLU` + `3~5`：3 个 `Block` | `[B, 64, 32, 32]` | 平滑限幅并还原通道宽度 |
| 第 1 次上采样 | `6`：`Upsample(2)` + `7`：`conv3x3` + `8~10`：3 个 `Block` | `[B, 64, 64, 64]` | 分辨率放大 2 倍 |
| 第 2 次上采样 | `11`：`Upsample(2)` + `12`：`conv3x3` + `13~15`：3 个 `Block` | `[B, 64, 128, 128]` | 分辨率放大 2 倍 |
| 第 3 次上采样 | `16`：`Upsample(2)` + `17`：`conv3x3` + `18`：`Block` | `[B, 64, 256, 256]` | 恢复原始分辨率 |
| 解码输出 | `19`：`conv3x3(64, 3)` | `[B, 3, 256, 256]` | 投影回 RGB 三通道图像 |

#### 代码解析

- `nn.Sequential` 里的每个子层都会按顺序获得数字索引，例如编码器第 0 层导出后的权重键名为 `taesd_encoder.0.weight`；解码器第 0 层是无参数的 `Clamp()`，所以解码器第一个带权重的层键名为 `taesd_decoder.1.weight`。这一层序与 ComfyUI 内置的 TAESD 加载器完全一致，不能随意增删层。
- 下采样卷积与上采样后的平滑卷积均设置 `bias=False`，一方面省去冗余偏置项，另一方面严格对齐官方 TAESD 权重结构。

---

### 3.5 TAESD：主类与潜空间统计缩放

在 3.4 节组装出编解码器两大部件的基础上，`TAESD` 主类进一步将它们与 ComfyUI 统计缩放参数及对外接口统一封装为完整的自编码器模块。这是 `models/taesd.py` 中最核心、也最容易在复现 SD1.5 与 ComfyUI 对接时踩坑的部分，它负责打通三套数值约定：

1. **像素值域约定**：第一阶段训练 TAESD 时，图像张量直接落在 `[0, 1]` 区间；而到了第三阶段训练 UNet 以及 ComfyUI 推理管线中，图像约定落在 `[-1, 1]` 区间。
2. **SD1.5 潜空间缩放协议**：SD1.5 与 ComfyUI 内部写死了一个经验缩放因子 $s_{\text{sd}} = 0.18215$。管线约定 VAE 编码输出乘以 $s_{\text{sd}}$ 后，送入 UNet 的潜变量应当服从均值 $0$、标准差 $1$ 的标准分布；UNet 去噪结束后，先除以 $s_{\text{sd}}$ 再交还给 VAE 解码。
3. **自研 TAESD 的分布对齐**：从零训练出来的 `taesd_encoder` 输出的原始潜变量 $z_{\text{raw}}$，其真实均值 $\mu$ 与标准差 $\sigma$ 往往并不严格等于 $0$ 和 $1$，必须通过 `vae_scale` 和 `vae_shift` 两个统计参数做一次线性映射，让它无痛接入 SD1.5 协议。

#### 统计缩放的数学推导

设第一阶段训练完成后，在训练集上统计得到原始潜变量 $z_{\text{raw}}$ 的均值为 $\mu$、标准差为 $\sigma$。`set_latent_stats` 按如下公式设定两个统计参数：

$$
\text{scale} = s_{\text{sd}} \cdot \sigma, \qquad \text{shift} = -\frac{\mu}{\text{scale}} = -\frac{\mu}{s_{\text{sd}} \cdot \sigma}
$$

**编码链路**：`encode` 方法先将 `[-1, 1]` 图像映射回 `[0, 1]`，编码后再用 `scale` 与 `shift` 做线性变换：

$$
z_{\text{comfy}} = \frac{z_{\text{raw}}}{\text{scale}} + \text{shift} = \frac{z_{\text{raw}} - \mu}{s_{\text{sd}} \cdot \sigma}
$$

随后 `train_unet.py` 或 ComfyUI 按照 SD1.5 协议给 $z_{\text{comfy}}$ 乘上 $s_{\text{sd}} = 0.18215$，系数 $s_{\text{sd}}$ 恰好完全抵消：

$$
z_{\text{unet}} = z_{\text{comfy}} \cdot s_{\text{sd}} = \frac{z_{\text{raw}} - \mu}{\sigma} \sim \mathcal{N}(0, 1)
$$

**解码链路**：当 UNet 去噪产出标准潜变量 $\hat{z}_{\text{unet}}$ 后，ComfyUI 先将其除以 $s_{\text{sd}}$ 得到 $z_{\text{comfy}} = \hat{z}_{\text{unet}} / s_{\text{sd}}$ 并送入 `decode`：

$$
\hat{z}_{\text{raw}} = (z_{\text{comfy}} - \text{shift}) \cdot \text{scale} = \left(\frac{\hat{z}_{\text{unet}}}{s_{\text{sd}}} + \frac{\mu}{s_{\text{sd}} \cdot \sigma}\right) \cdot (s_{\text{sd}} \cdot \sigma) = \hat{z}_{\text{unet}} \cdot \sigma + \mu
$$

刚好把标准分布的去噪结果精确还原回 `taesd_decoder` 训练时熟悉的原始潜空间分布，再经由 `sub(0.5).mul(2.0)` 映射回 `[-1, 1]` 图像空间。

#### 符号定义

1. $s_{\text{sd}}$：SD1.5 官方潜空间缩放常数 `0.18215`。
2. $\mu, \sigma$：原始编码器在样本上输出潜变量的真实均值与标准差。
3. $z_{\text{raw}}$：`taesd_encoder` 直接输出的原始潜变量。
4. $z_{\text{comfy}}$：对外暴露给 ComfyUI VAE 节点的潜变量，乘以 $s_{\text{sd}}$ 即化为标准正态分布。

#### 代码实现

```python
class TAESD(nn.Module):
    def __init__(self, latent_channels: int = 4, vae_scale: float = 0.18215, vae_shift: float = 0.0):
        super().__init__()
        self.taesd_encoder = build_taesd_encoder(latent_channels)
        self.taesd_decoder = build_taesd_decoder(latent_channels)
        self.vae_scale = nn.Parameter(torch.tensor(float(vae_scale)), requires_grad=False)
        self.vae_shift = nn.Parameter(torch.tensor(float(vae_shift)), requires_grad=False)

    def encode_raw(self, x_01):
        return self.taesd_encoder(x_01)

    def decode_raw(self, z_enc):
        return self.taesd_decoder(z_enc)

    def encode(self, x_m11):
        return (self.taesd_encoder(x_m11 * 0.5 + 0.5) / self.vae_scale) + self.vae_shift

    def decode(self, z_comfy):
        return self.taesd_decoder((z_comfy - self.vae_shift) * self.vae_scale).sub(0.5).mul(2.0)

    def set_latent_stats(self, mean: float, std: float, sd15_scale: float = 0.18215):
        scale = sd15_scale * max(std, 1e-6)
        shift = -mean / scale
        self.vae_scale.data.fill_(scale)
        self.vae_shift.data.fill_(shift)

    def forward(self, x_01):
        z = self.encode_raw(x_01)
        return self.decode_raw(z), z
```

#### 代码解析

```python
self.vae_scale = nn.Parameter(torch.tensor(float(vae_scale)), requires_grad=False)
self.vae_shift = nn.Parameter(torch.tensor(float(vae_shift)), requires_grad=False)
```

- `taesd_encoder` 与 `taesd_decoder` 中的所有 `nn.Conv2d` 权重与偏置默认 `requires_grad=True`，在训练中通过反向传播自动更新。
- 将 `vae_scale` 和 `vae_shift` 封装为 `requires_grad=False` 的 `nn.Parameter`，而非普通 Python 浮点数，基于三点考量：
  1. 作为 `nn.Parameter`，它们会自动进入 `state_dict()`，随模型权重一同写入 `.pt` 与 `.safetensors` 文件；
  2. 设置 `requires_grad=False` 保证它们不参与反向传播梯度更新，仅由训练结束后的统计校准公式精确写入；
  3. ComfyUI 原生 TAESD 加载器会在权重文件中直接读取 `vae_scale` 与 `vae_shift` 这两个精确键名，并套用上述缩放公式。

```python
def encode(self, x_m11):
    return (self.taesd_encoder(x_m11 * 0.5 + 0.5) / self.vae_scale) + self.vae_shift
```

- `x_m11 * 0.5 + 0.5`：将输入图像从 `[-1, 1]` 线性映射回 `[0, 1]`。
- 先除以 `self.vae_scale` 再加上 `self.vae_shift`，输出与 SD1.5 协议对齐的潜变量，形状 `[B, 4, 32, 32]`。

```python
def decode(self, z_comfy):
    return self.taesd_decoder((z_comfy - self.vae_shift) * self.vae_scale).sub(0.5).mul(2.0)
```

- 先执行 `encode` 的严格逆变换 `(z_comfy - self.vae_shift) * self.vae_scale`，送入解码器得到 `[0, 1]` 像素图。
- `.sub(0.5).mul(2.0)` 等价于 `(y - 0.5) * 2.0`，把像素范围重新映射回 `[-1, 1]`。

```python
def set_latent_stats(self, mean: float, std: float, sd15_scale: float = 0.18215):
    scale = sd15_scale * max(std, 1e-6)
    shift = -mean / scale
    self.vae_scale.data.fill_(scale)
    self.vae_shift.data.fill_(shift)
```

- `max(std, 1e-6)` 防止极端情况下标准差趋近于 $0$ 引发除零错误。
- `.data.fill_(...)` 在不破坏参数张量引用与设备位置的前提下，原地更新校准后的数值。

```python
def forward(self, x_01):
    z = self.encode_raw(x_01)
    return self.decode_raw(z), z
```

- 第一阶段训练专用入口：输入 `[0, 1]` 图像，返回重建图像 `decode_raw(z)` 与原始潜变量 `z`，方便训练脚本同时计算像素重建误差与潜变量分布正则项。