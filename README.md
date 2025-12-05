# Lumbar Spine Degenerative Classification

A deep learning project to classify lumbar spine degenerative conditions from MRI scans using PyTorch. This repository contains modular code for training and evaluating models like ResNet, EfficientNet, ConvNeXt, and Vision Transformers (ViT).

## 📂 Repository Structure

```
lumbar-spine-classification/
├── configs/                 # Configuration files
├── notebooks/               # Jupyter notebooks for exploration
├── scripts/                 # Executable scripts (train.py)
├── src/                     # Source code
│   ├── data/                # Dataset and transforms
│   ├── models/              # Model architectures
│   ├── training/            # Training loop and utilities
│   └── config.py            # Global configuration
├── results/                 # Saved checkpoints and logs
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## 🚀 Setup

1.  **Clone the repository:**
    ```bash
    git clone <repo-url>
    cd lumbar-spine-classification
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Data Setup:**
    *   Ensure you have the RSNA 2024 Lumbar Spine Degenerative Classification dataset (or a subset).
    *   Set the `RSNA_DATA_DIR` environment variable to your dataset path, or edit `src/config.py`.
    *   The dataset directory should contain:
        *   `train_images/`
        *   `train_subset.csv` (or `train.csv`)
        *   `train_label_coordinates_subset.csv` (or `train_label_coordinates.csv`)

## 🏋️ Training

To train a model, use the `scripts/train.py` script.

**Basic Usage:**
```bash
python scripts/train.py --model resnet18 --epochs 10
```

**Available Models:**
*   `plain_cnn` (Baseline)
*   `resnet18`
*   `efficientnet_b0`
*   `convnext_tiny`
*   `vit_base`

**Arguments:**
*   `--model`: Model architecture (default: `resnet18`)
*   `--epochs`: Number of training epochs (default: 8)
*   `--batch_size`: Batch size (default: 16)
*   `--lr`: Learning rate (default: 1e-4)
*   `--output_dir`: Directory to save checkpoints (default: `results`)
*   `--debug`: Run with a small subset of data for debugging.

**Example:**
```bash
python scripts/train.py --model efficientnet_b0 --lr 3e-4 --batch_size 32 --output_dir experiments/effnet
```

## 📊 Evaluation

(Coming soon: `scripts/evaluate.py` to evaluate trained models on the test set.)

## 🛠️ Development

*   **Code Style:** Please follow PEP 8 guidelines.
*   **Tests:** Run unit tests (if available) before committing changes.

## 📄 License

[MIT License](LICENSE)
