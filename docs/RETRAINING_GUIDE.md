# HQ-MedVision: User Retraining & Fine-Tuning Guide

This guide details how to retrain, benchmark, and deploy **HQ-MedVision** on your own Brain Tumor MRI datasets.

---

## 1. Preparing Your Dataset

Place your MRI slices into `data/processed/` or `data/raw/` in either of the following standard structures:

### Option A: Binary Diagnosis Structure (Healthy vs Tumor)
```
data/processed/
├── no_tumor/
│   ├── scan_001.png
│   └── scan_002.png
└── tumor/
    ├── scan_101.png
    └── scan_102.png
```

### Option B: Multi-Class Structure
```
data/processed/
├── glioma/
├── meningioma/
├── pituitary/
└── no_tumor/
```

> **Note**: Supported image formats include `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`. All images will automatically be resized to $128 \times 128$ and normalized.

---

## 2. Quick Local Testing: Synthetic MRI Generation

If you do not have external MRI scans downloaded yet, you can generate 100 realistic anatomical scans in seconds:

```bash
python scripts/generate_synthetic_data.py --num-samples 50 --size 128
```

---

## 3. Retraining the Models

### 3.1 Training the Hybrid Quantum Neural Network (QNN)
```bash
python scripts/train.py \
    --model hybrid \
    --epochs 10 \
    --batch-size 16 \
    --lr 0.001 \
    --n-qubits 4 \
    --q-depth 2 \
    --ansatz strongly_entangling \
    --feature-map angle
```

### 3.2 Training the Pure Classical CNN Baseline (For Comparison)
```bash
python scripts/train.py \
    --model classical \
    --epochs 10 \
    --batch-size 16 \
    --lr 0.001 \
    --n-qubits 4
```

### 3.3 Training the Quantum Kernel Support Vector Machine (QSVM)
```bash
python scripts/train.py \
    --model qsvm \
    --n-qubits 4 \
    --feature-map angle \
    --svm-c 1.0
```

---

## 4. Key CLI Arguments & Hyperparameters

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--model` | `hybrid` | Choice: `hybrid`, `classical`, `qsvm` |
| `--data-dir` | `./data/processed` | Path to MRI image folder |
| `--epochs` | `10` | Total training epochs |
| `--batch-size`| `16` | Batch size per training step |
| `--lr` | `0.001` | Initial learning rate for AdamW |
| `--n-qubits` | `4` | Number of quantum wires (latent feature dimension) |
| `--q-depth` | `2` | Number of entangling variational layers |
| `--ansatz` | `strongly_entangling` | Quantum ansatz: `strongly_entangling`, `real_amplitudes`, `qcnn` |
| `--feature-map`| `angle` | Feature map: `angle`, `zz`, `amplitude` |
| `--backbone` | `custom_conv` | Feature extractor: `custom_conv`, `resnet18` |
| `--device` | `cpu` | Device: `cpu` or `cuda` |
| `--patience` | `5` | Early stopping patience (epochs without validation improvement) |

---

## 5. Evaluating Checkpoints

Evaluate any saved checkpoint on the unseen test set to generate ROC curves and Confusion Matrices:

```bash
python scripts/evaluate.py --model hybrid --checkpoint checkpoints/best_model.pt
```

Results and plots will be automatically written to `docs/`:
- `docs/eval_confusion_matrix.png`
- `docs/eval_roc_curve.png`

---

## 6. Launching the Interactive Web Dashboard

Launch the Streamlit interface to test your trained model with drag-and-drop MRI files and live circuit inspection:

```bash
python scripts/run_app.py
```
Or directly:
```bash
streamlit run src/app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.
