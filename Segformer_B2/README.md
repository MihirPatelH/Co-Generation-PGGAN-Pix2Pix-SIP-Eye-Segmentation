# SegFormer-B2 for Eye Segmentation

## About SegFormer

[SegFormer](https://arxiv.org/abs/2105.15203) is a transformer-based semantic segmentation model that combines a hierarchical **Mix Transformer (MiT)** encoder with a lightweight **MLP decoder**. Unlike traditional segmentation models, SegFormer avoids positional encodings and complex decoders, making it efficient and highly scalable. The **B2 variant** offers a strong balance between accuracy and computational cost.

This project fine-tunes `nvidia/segformer-b2-finetuned-ade-512-512` from Hugging Face for **4-class eye segmentation**: background, sclera, iris, and pupil.

---

## Installation

```bash

# Install dependencies (Python 3.10+ recommended)
pip install -r requirements.txt
```

> **Note:** A CUDA-compatible GPU is recommended for training.

---

## Datasets

The project uses **3 datasets** stored in the `DATASETS/` folder:

### 1. MOBIUS (`DATASETS/2000_mobius/`)
An **original, real-world** dataset of mobile eye images with manually annotated segmentation masks.
*(Dataset not included — see [Download Datasets](../README.md#download-datasets))*

### 2. SBVPI (`DATASETS/SBVPI_training_dataset/`)
An **original, real-world** Sclera Blood Vessel Pattern Identification dataset with eye images and annotated masks.
*(Dataset not included — see [Download Datasets](../README.md#download-datasets))*


### 3. Generated Synthetic Dataset
A **fully synthetic** dataset (700 samples at 400×300 resolution) used to augment the training process. The segmentation **masks were generated using PGGAN**, and the corresponding **eye images were synthesized from those masks using Pix2Pix** (image-to-image translation).

*(Note: The generated dataset files are not included in this repository due to size constraints, but they represent the combined output of the prior pipeline steps.)*

### Mask Color Encoding

All masks across every dataset follow this RGB encoding:

| Class      | RGB Color      | Visualization |
|------------|----------------|---------------|
| Background | `(0, 0, 0)`   | ⬛ Black       |
| Sclera     | `(255, 0, 0)` | 🟥 Red         |
| Iris       | `(0, 255, 0)` | 🟩 Green       |
| Pupil      | `(0, 0, 255)` | 🟦 Blue        |

---

## 🐍 Python Files

### `Seg_former_B2_0.2.py` — Training Script

The main training pipeline for fine-tuning SegFormer-B2.

| Component | Description |
|-----------|-------------|
| `EyeSegmentationDataset` | Custom PyTorch Dataset — loads images and RGB masks, converts masks to class-index labels (0–3) |
| `get_transforms()` | Albumentations pipeline — resize to 512×512, horizontal flip, normalization |
| `compute_all_metrics()` | Computes per-class **Dice (F1)**, **IoU**, **Precision**, and **Recall** |
| `train_one_epoch()` | Training loop with loss computation and metric tracking |
| `validate()` | Validation loop (no gradients) with metric evaluation |

**Training config:** AdamW optimizer (lr=5e-5), CrossEntropyLoss, 15 epochs, batch size 4, input 512×512.

The script saves the **best model** (highest average validation score) and the **last model** after training finishes.

---

### `visulisation_model.py` — Batch Mask Generation (Inference)

Runs inference on an entire folder of images and saves predicted segmentation masks as RGB-colored PNGs.

| Component | Description |
|-----------|-------------|
| `InferenceDataset` | Loads images without masks, preserving original filenames and dimensions |
| `get_inference_transforms()` | Deterministic transforms (resize + normalize, no augmentations) |
| `convert_to_color_mask()` | Maps class indices (0–3) back to RGB colors |
| `run_inference()` | Loads model, processes images in batches, resizes masks to original size, and saves them |

Output masks are saved as `<original_name>_mask.png` using nearest-neighbor interpolation to prevent color blending.

---

### `visualize_predictions.py` — Visual Comparison

Generates side-by-side comparison plots (**Raw Image** | **Ground Truth** | **Prediction**) for qualitative evaluation.

| Component | Description |
|-----------|-------------|
| `decode_segmentation()` | Converts class-index mask to RGB color mask |
| `preprocess_image()` | Resizes and normalizes images for inference |
| `rgb_mask_to_class()` | Converts RGB ground truth mask to class-index labels |
| `run_visualization()` | Randomly picks 6 images, runs inference, and saves 3-panel comparison plots |

---

## 🚀 Training

### Step 1 — Set Dataset Paths

Edit the dataset paths in `Seg_former_B2_0.2.py`:

```python
train_dataset = EyeSegmentationDataset(
    image_dir="DATASETS/<your_dataset>/training/images",
    mask_dir="DATASETS/<your_dataset>/training/masks",
    transform=get_transforms()
)
val_dataset = EyeSegmentationDataset(
    image_dir="DATASETS/<your_dataset>/validation/images",
    mask_dir="DATASETS/<your_dataset>/validation/masks",
    transform=get_transforms()
)
```

### Step 2 — Run Training

```bash
python Seg_former_B2_0.2.py
```

The best and last models are saved to the directories specified in the script.

### Step 3 — Generate Masks on New Images

Edit `MODEL_PATH`, `IMAGE_DIR`, and `OUTPUT_DIR` in `visulisation_model.py`, then:

```bash
python visulisation_model.py
```

### Step 4 — Visualize Results

Edit the paths in `visualize_predictions.py`, then:

```bash
python visualize_predictions.py
```

---


