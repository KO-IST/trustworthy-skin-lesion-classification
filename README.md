# Trustworthy AI for Skin Cancer Image Classification

This is the implementation of our [IEEE ICAIIA 2026](doi: 10.1109/ICAIIA70172.2026.11691912.) paper. We proposed a framework for trustworthy multi-class skin lesion classification. We used the **ISIC 2018 Task 3** dataset. We compared several standard CNN/Transformer backbones with Kolmogorov-Arnold Network (KAN) classifiers, with explainability via Grad-CAM and Integrated Gradients, latent-space analysis, and prediction-stability analysis across multiple runs.

---

## Project Structure

```
skin-lesion-cnn-kan/
├── README.md
├── .gitignore
├── requirements.txt
├── configs.json
├── demo.py
├── models/
│   ├── models.py               — Model factory (timm + optional KAN head)
│   ├── cnn_kan.py              — CNN-KAN hybrid model definition
│   └── datasets.py             — Dataset class, augmentation, data loading
├── pipeline/
│   ├── training.py             — Training loop with early stopping & logging
│   ├── testing.py              — Single model & ensemble evaluation
│   └── utils.py                — Config loader, EarlyStopping, seed, model profiles
└── xAI/
    ├── gradcam.py              — Grad-CAM visualisations per stability group
    ├── integrated_gradients.py — Integrated Gradients for Mamba models
    ├── latent_space.py         — PCA / t-SNE / UMAP latent space plots
    ├── analysis.py             — Prediction stability analysis across runs
    └── latent_analysis.sh      — Shell script to batch-run latent analysis
```

---

## Dataset

This project uses the **ISIC 2018 Challenge – Task 3** dataset (7-class skin lesion classification).

**Classes:** MEL · NV · BCC · AKIEC · BKL · DF · VASC

Download the dataset from the [ISIC Archive](https://challenge.isic-archive.com/data/#2018) and place it inside the `data/` folder:

```
data/
├── ISIC2018_Task3_Training_Input/
├── ISIC2018_Task3_Validation_Input/
├── ISIC2018_Task3_Test_Input/
├── ISIC2018_Task3_Training_GroundTruth/
├── ISIC2018_Task3_Validation_GroundTruth/
└── ISIC2018_Task3_Test_GroundTruth/
```

---

## Installation

Create a venv and run the commands below
```bash
git clone https://github.com/AnushaAugustine/trustworthy-skin-lesion-classification.git
cd trustworthy-skin-lesion-classification
pip install -r requirements.txt
pip install pykan
```

---

## Configuration

All paths and hyperparameters are in `configs.json`. Update the paths to match your setup before running.

Per-backbone hyperparameters (input size, batch size, learning rate) are defined in `pipeline/utils.py --> MODEL_PROFILES` and override the global config automatically.

To train KAN variants, set `"use_kan": true` in `configs.json`. Model filenames will automatically get a `-KAN` suffix.

---

## Usage

### Run full experiment pipeline

```bash
python demo.py
```

This trains each backbone across all configured runs, evaluates on the test set, and runs ensemble evaluation.

### Run stability analysis

After training, run `xAI/analysis.py` to classify each test image as always correct, always wrong, or unstable across runs:

```bash
python xAI/analysis.py
```

This generates per-backbone and global stability CSVs used by the XAI scripts.

### Run Grad-CAM

```bash
python xAI/gradcam.py
```

Generates class activation maps for each stability group (always correct, always wrong, unstable). Requires stability CSVs from the previous step.

### Run Integrated Gradients (Mamba)

```bash
python xAI/integrated_gradients.py
```

Used for the Mamba backbone where Grad-CAM is not applicable.

### Run latent space analysis

```bash
bash xAI/latent_analysis.sh
```

Generates PCA, t-SNE, and UMAP plots per backbone from saved embeddings.

---

## Model hyperparameters used

| Backbone | Type | Input Size |
|---|---|---|
| `convnext_base` | CNN | 224 x 224 |
| `swin_tiny_patch4_window7_224` | Transformer | 224 x 224 |
| `efficientnet_b5` | CNN | 448 x 448|
| `tf_efficientnetv2_s` | CNN | 384 x 384 |
| `maxvit_base_tf_224` | Hybrid | 224 x 224 |
| `seresnext50_32x4d` | CNN | 224 x 224 |
| `mambaout_small_rw` | Mamba | 224 x 224 |

All backbones are loaded via [timm](https://github.com/huggingface/pytorch-image-models). The KAN variant replaces the final linear head with a `KANLayer`.

---

## Results Structure

```
results/
└── <experiment_name>/
    ├── models/                          — Saved checkpoints (.pth)
    ├── single/<backbone>/results/       — Per-backbone metrics, plots
    ├── ensemble/results/                — Ensemble metrics and plots
    ├── stability_analysis/              — Stability CSVs per backbone
    └── TrainLogs/                       — Loss and metric curves per run
```

---

## Citation

If you use this code, please cite:

```
A. Augustine, I. Al-Dhamari, J. Jurjens, A. Al-Dhamari and M. S. Mohammed, "Trustworthy AI for Skin Cancer Image Classification," 2026 IEEE 1st International Conference on Artificial Intelligence Implementation & Applications (ICAIIA), Putrajaya, Malaysia, 2026, pp. 232-237, doi: 10.1109/ICAIIA70172.2026.11691912.
```
