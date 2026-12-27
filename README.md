# Structure-Aware Riemannian Flow Matching (SA-RFM)
[![Conference](https://img.shields.io/badge/ICML_2026-Poster-blue.svg)](https://icml.cc/)
[![Language](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/PyTorch-2.6.0-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

🌐 **English** | **[简体中文](README_zh.md)**

> 📌 **ICML 2026 Poster**  
> Official implementation of **Structure-Aware Riemannian Flow Matching for Hyperspectral and Multispectral Image Registration and Fusion**.

---

## 📖 Overview

**SA-RFM** is a flow matching-based framework designed for the joint **registration** and **fusion** of hyperspectral images and multispectral images.

The method aims to improve spatial alignment and spectral reconstruction by introducing a structure-aware flow matching strategy.

---

## 🧩 Framework

<p align="center">
  <img width="100%" alt="SA-RFM Framework Diagram" src="https://github.com/user-attachments/assets/b01bb4fe-ca2a-4a7c-9c52-accbca09f249" />
</p>

<p align="justify">
  <em>Figure 2. The proposed SA-RFM framework. (a) Architecture of the fusion modules and velocity network, where both the encoders and decoder are constructed using ConvBlocks. (b) The training scheme involving data sampling at various time steps. (c) Illustration of the proposed Riemannian metric formulated in Eq. (7), which assigns higher transport costs across texture directions and lower costs along them.</em>
</p>

---

## 🚀 Getting Started

### 1. Clone the Repository & Install Dependencies

Clone this repository and install the required packages:

```bash
git clone https://github.com/ZhangQuan-hub/SA-RFM.git
cd SA-RFM
pip install -r requirements.txt
```

### 2. Download Datasets

The benchmark hyperspectral datasets (Chikusei, Botswana and Pavia University) used in this project are available at:

🔗 [ZhangQuan-hub/HyperspectralDatasets - v2 Release](https://github.com/ZhangQuan-hub/HyperspectralDatasets/releases/tag/v2)

For the **Xiongan dataset**, please also refer to the original published paper:

🔗 [雄安新区马蹄湾村航空高光谱遥感影像分类数据集](https://www.ygxb.ac.cn/rc-pub/front/front-article/download/4170745/lowqualitypdf/%E9%9B%84%E5%AE%89%E6%96%B0%E5%8C%BA%E9%A9%AC%E8%B9%84%E6%B9%BE%E6%9D%91%E8%88%AA%E7%A9%BA%E9%AB%98%E5%85%89%E8%B0%B1%E9%81%A5%E6%84%9F%E5%BD%B1%E5%83%8F%E5%88%86%E7%B1%BB%E6%95%B0%E6%8D%AE%E9%9B%86.pdf)

Place the downloaded `.mat` datasets under `data/` (keeping the provided `data/srf/gf1_srf.mat`).

### 3. Run Training & Evaluation

The unified training and evaluation entry script is:

```bash
main.py
```

You can start training and final evaluation directly by running (Note that you should first download the datasets into `data/`):

```bash
# Train & evaluate SA-RFM (e.g., PaviaU / Pavia / Botswana / Chikusei / Xiongan / Urban / Houston / dc / CAVE)
python main.py --dataset PaviaU --lr_deform_type elastic --lr_deform_degree medium --epochs 200 --batch_size 12 --n_batches 48 --seed 42 --gpu 0

# Evaluate a trained checkpoint via ODE solver
python main.py --dataset PaviaU --lr_deform_type elastic --lr_deform_degree medium --eval_only --steps 1 --checkpoint outputs/output_elastic_medium/SAFM/PaviaU/4x/PaviaU_SAFM_final.pth --gpu 0
```

---

## 🛠️ Acknowledgements

The implementation was developed with the assistance of **Claude 4.5 Sonnet** and includes corresponding comments for better readability.

---

## 📝 Citation

If you find this work or code useful for your research, please consider citing our ICML 2026 paper ([PMLR](https://proceedings.mlr.press/v306/zhang26df.html) | [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26df/zhang26df.pdf) | [OpenReview](https://openreview.net/forum?id=s7PdLEWyyW)):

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
