# Structure-Aware Riemannian Flow Matching (SA-RFM)
[![Conference](https://img.shields.io/badge/ICML_2026-Poster-blue.svg)](https://icml.cc/)
[![Language](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-2.6.0-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

🌐 **[English](README.md)** | **简体中文**

> 📌 **ICML 2026 Poster**  
> 论文 **Structure-Aware Riemannian Flow Matching for Hyperspectral and Multispectral Image Registration and Fusion** 的官方开源实现。

---

## 📖 项目简介

**SA-RFM** 是一个基于流匹配（Flow Matching）的框架，用于高光谱图像（HSI）与多光谱图像（MSI）的联合**配准（Registration）**与**融合（Fusion）**。

该方法通过引入结构感知的黎曼流匹配策略（Structure-Aware Riemannian Flow Matching），在非刚性几何畸变场景下有效提升空间配准精度与光谱重建保真度。

---

## 🧩 整体框架

<p align="center">
  <img width="100%" alt="SA-RFM Framework Diagram" src="https://github.com/user-attachments/assets/b01bb4fe-ca2a-4a7c-9c52-accbca09f249" />
</p>

<p align="justify">
  <em>图 2. 所提 SA-RFM 框架示意图。(a) 融合模块与速度场网络结构，编码器与解码器均由卷积模块构建。(b) 不同时间步采样下的流匹配训练流程。(c) 论文公式 (7) 定义的黎曼度量示意图：在跨越图像纹理方向施加更高的传输代价，而在沿纹理方向保持更低的传输代价。</em>
</p>

---

## 🚀 快速开始

### 1. 克隆仓库并安装依赖

```bash
git clone https://github.com/ZhangQuan-hub/SA-RFM.git
cd SA-RFM
pip install -r requirements.txt
```

### 2. 下载数据集

本项目所使用的基准高光谱数据集（Chikusei、Botswana 和 Pavia University 等）可在以下地址下载：

🔗 [ZhangQuan-hub/HyperspectralDatasets - v2 Release](https://github.com/ZhangQuan-hub/HyperspectralDatasets/releases/tag/v2)

**雄安（Xiongan）数据集**请参考原发表论文获取：

🔗 [雄安新区马蹄湾村航空高光谱遥感影像分类数据集](https://www.ygxb.ac.cn/rc-pub/front/front-article/download/4170745/lowqualitypdf/%E9%9B%84%E5%AE%89%E6%96%B0%E5%8C%BA%E9%A9%AC%E8%B9%84%E6%B9%BE%E6%9D%91%E8%88%AA%E7%A9%BA%E9%AB%98%E5%85%89%E8%B0%B1%E9%81%A5%E6%84%9F%E5%BD%B1%E5%83%8F%E5%88%86%E7%B1%BB%E6%95%B0%E6%8D%AE%E9%9B%86.pdf)

请将下载好的 `.mat` 数据集放置到 `data/` 目录下（保留仓库自带的 `data/srf/gf1_srf.mat` 即可）。

### 3. 运行训练与评测

统一的训练与测试入口脚本为：

```bash
main.py
```

将数据集放入 `data/` 后，即可直接启动训练与最终指标评测（支持 `elastic`、`homography`、`turbulence` 等非刚性畸变，自动计算 PSNR / SSIM / SAM / ERGAS / RMSE）：

```bash
# 训练并评测 SA-RFM（支持 PaviaU / Pavia / Botswana / Chikusei / Xiongan / Urban / Houston / dc / CAVE 等数据集）
python main.py --dataset PaviaU --lr_deform_type elastic --lr_deform_degree medium --epochs 200 --batch_size 12 --n_batches 48 --seed 42 --gpu 0

# 加载已训练权重，通过 ODE 求解器执行推理与指标评测
python main.py --dataset PaviaU --lr_deform_type elastic --lr_deform_degree medium --eval_only --steps 1 --checkpoint outputs/output_elastic_medium/SAFM/PaviaU/4x/PaviaU_SAFM_final.pth --gpu 0
```

---

## 🛠️ 致谢

本项目的代码实现借助了 **Claude 4.5 Sonnet** 的辅助，并添加了详细注释以提升可读性。

---

## 📝 引用

如果本工作或代码对你的研究有所帮助，欢迎引用我们的 ICML 2026 论文（[PMLR](https://proceedings.mlr.press/v306/zhang26df.html) | [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26df/zhang26df.pdf) | [OpenReview](https://openreview.net/forum?id=s7PdLEWyyW)）：

```bibtex
@InProceedings{pmlr-v306-zhang26df,
  title     = {Structure-Aware {R}iemannian Flow Matching for Registration and Fusion of Hyperspectral and Multispectral Images},
  author    = {Zhang, Quan and Li, Jun and Zhu, Weilong and Li, Mingyang and Shen, Qinmu and Peng, Yuanxi},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {156971--156994},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR}
}
```
