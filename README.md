# Mel-Diffusion 数据增强 — 水声调制识别复现项目

## 项目概述

复现论文 **"Diffusion Model-Based Data Augmentation With Mel Spectrogram for Automatic Modulation Recognition in Underwater Acoustic Communication"** (Huang, Fan & Su, IEEE IoT J. 2026)

使用 **Mel-Diffusion** 扩散模型对水声信号进行数据增强，提升自动调制识别（AMR）在数据稀缺场景下的性能。

## 数据集

| 数据集 | 来源 | 调制类型 | 每类样本 | 总样本 |
|--------|------|:--------:|:--------:|:------:|
| Trestle（青岛实测）| 青岛海域，2020 | 7类 (2FSK/4FSK/2PSK/4PSK/16QAM/64QAM/OFDM) | 200 | 1400 |

## 目录结构

```
mel_diffusion/                  # 主代码目录
├── config.py                   # 全部实验参数配置
├── diffusion_model.py          # Mel-Diffusion 模型 (DDPM+DiT)
├── preprocessing.py            # Mel频谱图预处理 + GL重建
├── classifier.py               # Mel分类器 + DualClassifier
├── iq_classifier.py            # I/Q Dual Classifier
├── train_trestle.py            # 扩散模型训练主脚本
├── experiment_sampling_rate.py # 降采样频率实验
├── experiment_sr_multiseed.py  # 多随机种子验证
├── experiment_subsampling.py   # 数据稀缺度实验
├── eval_336k_mm.py             # 336kHz多模态融合实验
├── data/                       # 数据（.gitignore排除）
├── checkpoints/                # 模型权重（.gitignore排除）
├── checkpoints_336k/           # 各采样率权重
├── checkpoints_84k/
├── checkpoints_56k/
├── checkpoints_48k/
└── results/                    # 实验结果（.gitignore排除）

archive/                        # 归档目录
├── 01_code/                    # 核心代码
├── 02_paper/                   # 论文PDF
├── 03_experiments/             # 实验结果JSON+图表
├── 04_reports/                 # 工作报告
├── 05_logs/                    # 训练日志
└── 06_checkpoints/             # 模型检查点
```

## 核心结果

| 排名 | 采样率 | 最佳方案 | 最高准确率 |
|:---:|:------:|:--------:|:---------:|
| 1 | 336 kHz | Dual+定向增强 | **99.05%** |
| 2 | 48 kHz | I/Q Dual+增强 | 98.58% |
| 3 | 84/56 kHz | I/Q Dual+增强 | 97.63% |

**最佳性价比：** 84kHz，仅用25%计算量达336kHz同级性能

## 关键复现差异

| 项目 | 原文 | 本项目 | 原因 |
|------|:---:|:-----:|------|
| 数据集 | 9类×400-500条 | **7类×200条** | 实测数据限制 |
| Guidance Scale | 2.0 | **1.0** | 小数据GS=1.0更优 |
| BATCH_SIZE | 大 | **8** | 4GB VRAM限制 |
| LR | 1e-4 | **5e-5** | 稳定训练 |
| GL迭代 | 50 | **60** | 略优于原文 |
