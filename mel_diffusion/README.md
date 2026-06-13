# Mel-Diffusion: Data Augmentation for UWA AMR

Reproducing **"Diffusion Model-Based Data Augmentation With Mel Spectrogram for Automatic Modulation Recognition in Underwater Acoustic Communication"** (Huang, Fan & Su, IEEE IoT Journal 2026)

## 🎯 项目目标

复现论文的核心方法：使用扩散模型在 Mel 频谱图上进行数据增强，提升水声通信中自动调制识别（AMR）的精度。

## 📁 项目结构

`
mel_diffusion/
├── config.py               # 所有配置参数 (signal/Mel/diffusion/training)
├── signal_generator.py      # 9种调制信号生成 (2/4/8/16FSK, 2/4PSK, 16/64QAM, OFDM)
├── channel_sim.py           # UWA信道仿真 (Bellhop等效统计模型)
├── preprocessing.py         # Mel频谱图转换 + Griffin-Lim重建
├── diffusion_model.py       # Mel-Diffusion模型 (DDPM + Transformer + DPFFN + DDIM)
├── classifier.py            # AMR分类器 (CNN)
├── train_diffusion.py       # 扩散模型训练管线
├── train_classifier.py      # 分类器训练 + 增强效果评估
├── data/                    # 数据集目录
├── checkpoints/             # 模型权重
├── results/                 # 可视化结果
└── requirements.txt         # 依赖
`

## 🚀 使用步骤

### 1️⃣ 安装依赖

`ash
pip install torch torchaudio scipy matplotlib librosa einops tqdm
`

### 2️⃣ 运行完整管线

`ash
cd mel_diffusion
python train_diffusion.py
`

这将会：
1. 生成 9 种调制信号的仿真数据集（含UWA信道效应）
2. 转换为 Mel 频谱图
3. 训练 Mel-Diffusion 模型
4. 用 DDIM 采样生成增强数据
5. 可视化原始 vs 生成结果

### 3️⃣ 评估增强效果

`ash
python train_classifier.py
`

对比使用增强前后 AMR 分类器的准确率。

## 🔬 论文复现细节

| 项目 | 论文参数 | 实现 |
|------|---------|------|
| 调制类型 | 2/4/8/16FSK, 2/4PSK, 16/64QAM, OFDM | ✅ |
| 采样率 | 96 kHz | ✅ |
| 带宽 | 21-27 kHz | ✅ |
| SNR范围 | -5 ~ 13 dB @ 2dB间隔 | ✅ |
| 每类样本数 | 200 / SNR | ✅ |
| Mel频谱维度 | 128 bins | ✅ |
| 扩散模型架构 | DDPM + Transformer (DiT-style) | ✅ |
| Patch size | 4x4 (最优) | ✅ |
| Hidden size | 192 | ✅ |
| Depth | 8层 | ✅ |
| DPFFN | Depthwise-Pointwise FFN | ✅ |
| DDIM采样 | 50步 (10-100) | ✅ |
| Griffin-Lim重建 | ~60迭代 | ✅ |
| 信道仿真 | Bellhop模型 (统计等效) | ✅ |

## 📝 备注

- **数据集**: 论文使用丹江口水库和黄海实测数据。在等待作者回复期间，代码先使用 Bellhop 等效信道模型生成仿真数据。拿到实测数据后，直接替换 data/ 目录即可。
- **GPU**: 默认使用 CUDA，如果只有 CPU 请设置 config.py 中 DEVICE = 'cpu'。
- **训练时间**: 150K 迭代在 RTX 4090 上约 2-3 小时，RTX 3050 上约 6-8 小时。
