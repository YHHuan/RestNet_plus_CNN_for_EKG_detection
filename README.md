# Multi-modal EKG Disease Detection
## ResNet (1-D Signal) + DenseNet (EKG Image) Fusion for Pulmonary Embolism Detection

A dual-branch deep learning model that jointly processes **raw 12-lead ECG signals** and **EKG printout photos** for binary Pulmonary Embolism (PE) classification.

---

## Architecture

```
Raw ECG tensor                     EKG photo
(B, 15, T)                         (B, 3, H, W)
     │                                   │
     ▼                                   ▼
┌──────────┐                     ┌──────────────┐
│ ResNet1D │                     │ SimpleDenseNet│
│  (1-D)   │                     │   (2-D)      │
└────┬─────┘                     └──────┬───────┘
     │  (B, 256)                        │  (B, 256)
     └──────────────┬───────────────────┘
                    │  concat → (B, 512)
                    ▼
              ┌──────────┐
              │ MLP Fusion│
              │  512→256→2│
              └──────────┘
                    │
              Binary output
             (No PE / PE)
```

### Signal Branch — `ResNet1D`

| Layer | Details |
|-------|---------|
| Stem | Conv1D(ch→64, k=15, s=2) → BN → ReLU → MaxPool |
| Layer 1 | 2× BasicBlock1D(64→64) |
| Layer 2 | 2× BasicBlock1D(64→128, s=2) |
| Layer 3 | 2× BasicBlock1D(128→256, s=2) |
| Head | AdaptiveAvgPool → Dropout(0.3) → Linear(256→256) |

Each `BasicBlock1D` uses kernel size 7 and in-block Dropout(0.1), matching ECG's longer temporal patterns compared to standard ResNet kernel sizes.

### Image Branch — `SimpleDenseNet`

| Stage | Dense layers | Growth rate |
|-------|-------------|-------------|
| Block 1 | 4 | 16 |
| Transition 1 | — | halve channels |
| Block 2 | 6 | 16 |
| Transition 2 | — | halve channels |
| Block 3 | 8 | 16 |

Each dense layer uses Dropout2D(0.2). Head: AdaptiveAvgPool2d → Dropout(0.3) → Linear(nf→256).

### Fusion Head

```
BN(512) → Linear(512→512) → BN → ReLU → Dropout(0.4)
        → Linear(512→256)  → BN → ReLU → Dropout(0.4)
        → Linear(256→2)
```

---

## Design Choices

| Decision | Rationale |
|----------|-----------|
| 1-D ResNet for signal | Directly learns temporal features without manual feature engineering |
| DenseNet for image | Feature reuse well-suited to fine-grained EKG printout patterns |
| Late fusion (concat) | Each modality trained independently before merging avoids gradient interference |
| Label smoothing (ε=0.1) | Reduces overconfidence on small medical datasets |
| OneCycleLR | Fast warm-up + cosine decay; outperforms fixed LR in limited-data settings |
| Gradient clipping (max=1.0) | Stabilizes training with mixed signal/image gradients |
| Image crop | Removes non-clinical header/footer from EKG printout photos |
| Ensemble of 3 | Reduces variance; each member trained with a different random seed |

---

## Requirements

```
torch>=1.13
torchvision
scikit-learn
matplotlib
seaborn
Pillow
tqdm
numpy
```

Install with:
```bash
pip install torch torchvision scikit-learn matplotlib seaborn pillow tqdm numpy
```

---

## Data Format

Training data is **not included** (patient privacy).

The pipeline expects a pickle file (`data_before.pkl`) containing a Python list of tuples:

```python
[(filename: str, ecg_tensor: torch.Tensor, label: int), ...]
```

| Field | Description |
|-------|-------------|
| `filename` | e.g. `"12345.jpg"` — used to locate the corresponding EKG photo |
| `ecg_tensor` | shape `(15, T)` or `(1, 15, T)` — raw ECG signal, 15 channels |
| `label` | `1` = PE positive, any other value → remapped to `0` |

### Image directory structure

```
image_dir/
├── protocol/
│   ├── A/
│   │   └── *.jpg
│   └── B/
│       └── *.jpg
└── report/
    ├── A/
    │   └── *.jpg
    └── B/
        └── *.jpg
```

Images are looked up by filename across all four subdirectories. A gray 224×224 placeholder is substituted when an image is missing.

---

## Usage

### Step 0 (optional) — pre-split data

```bash
python data_prep_multimodal.py \
    --input  data_before.pkl \
    --out-dir splits/
```

This saves `splits/train.pkl`, `splits/val.pkl`, `splits/test.pkl` for inspection or reuse.

### Step 1 — train

**Ensemble (default, 3 models):**
```bash
python multimodal_ekg.py \
    --data-path  data_before.pkl \
    --image-dir  /path/to/EKG \
    --out-dir    checkpoints/
```

**Single model:**
```bash
python multimodal_ekg.py \
    --data-path  data_before.pkl \
    --image-dir  /path/to/EKG \
    --out-dir    checkpoints/ \
    --no-ensemble
```

**With interactive crop preview:**
```bash
python multimodal_ekg.py \
    --data-path  data_before.pkl \
    --image-dir  /path/to/EKG \
    --show-preview
```

### All arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data-path` | *(required)* | Path to `data_before.pkl` |
| `--image-dir` | *(required)* | Root directory of EKG images |
| `--out-dir` | `.` | Directory for saved checkpoints |
| `--num-epochs` | `100` | Max training epochs |
| `--lr` | `1e-3` | Peak learning rate for OneCycleLR |
| `--batch-size` | `32` | Mini-batch size |
| `--num-workers` | `2` | DataLoader worker processes |
| `--num-ensemble` | `3` | Number of ensemble members |
| `--no-ensemble` | flag | Train a single model |
| `--crop-top` | `0.17` | Fraction of image height cropped from top |
| `--crop-bottom` | `0.04` | Fraction of image height cropped from bottom |
| `--show-preview` | flag | Interactive crop preview before training |
| `--preview-samples` | `3` | Number of images shown in preview |
| `--train-ratio` | `0.7` | Training set fraction |
| `--val-ratio` | `0.15` | Validation set fraction |
| `--seed` | `42` | Random seed for data splitting |

---

## Google Colab

The script runs on Colab without modification. Mount Drive first, then pass paths via arguments:

```python
from google.colab import drive
drive.mount('/content/drive')

!python multimodal_ekg.py \
    --data-path /content/drive/MyDrive/EKG/data_before.pkl \
    --image-dir /content/drive/MyDrive/EKG \
    --out-dir   /content/drive/MyDrive/EKG/checkpoints \
    --num-workers 0
```

> Use `--num-workers 0` on Colab to avoid DataLoader multiprocessing issues.

---

## Outputs

| File | Description |
|------|-------------|
| `checkpoints/best_model.pth` | Best single-run checkpoint (state dict + optimizer + metrics) |
| `checkpoints/ensemble_model_0.pth` | Ensemble member 0 state dict |
| `checkpoints/ensemble_model_N.pth` | Ensemble member N state dict |
| `confusion_matrix.png` | Confusion matrix on test set |

Console output per epoch:
```
Epoch [ 10/100] train loss 0.4821  acc 76.34% | val loss 0.5103  acc 73.21%  AUC 0.7814
  → Saved best model  val_acc=73.21%
```

Final test evaluation prints accuracy, AUC, and a full classification report including sensitivity / specificity per class.

---

## Bugs Fixed vs. Original (`fig+tensor.py`)

| Bug | Original | Fixed |
|-----|----------|-------|
| Deprecated `torch.save` kwarg | `_use_new_zipfile_serialization=False` (removed in PyTorch 2.x; raises `TypeError`) | Removed |
| Hardcoded data path | `base_dir='C:/Users/bml_ai/Downloads/EKG'` | `argparse --data-path` / `--image-dir` |
| Hardcoded save path | `torch.load('best_model.pth')` | `os.path.join(out_dir, 'best_model.pth')` |
| No unified train/eval loop | Duplicated forward/backward code | `run_epoch()` handles both |
| No progress bars | Plain `print` every 10 batches | `tqdm` per epoch |
| Config buried in source | `config = {...}` dict in `main()` | `argparse` CLI |
| Non-importable module | Script-level side effects | All runtime code inside `main()` |

---

## Project Structure

```
.
├── multimodal_ekg.py        # Model definition, training, evaluation
├── data_prep_multimodal.py  # Optional: pre-split data into train/val/test pkl
└── README.md
```

---

## Disclaimer

This software is for **educational and research purposes only**. It does not constitute medical advice and is not validated for clinical use. All data used in development was handled in accordance with applicable privacy regulations.
