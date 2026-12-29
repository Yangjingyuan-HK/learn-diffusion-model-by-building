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
