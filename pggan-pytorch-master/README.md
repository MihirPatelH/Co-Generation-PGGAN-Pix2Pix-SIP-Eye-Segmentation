# PGGAN – Synthetic Mask Generation for MOBIUS Dataset

PyTorch implementation of [Progressive Growing of GANs (PGGAN)](http://research.nvidia.com/sites/default/files/pubs/2017-10_Progressive-Growing-of//karras2017gan-paper.pdf), adapted for **generating synthetic segmentation masks** from the MOBIUS eye dataset.

> This project uses PGGAN to progressively grow a generative model that learns to produce realistic eye-region segmentation masks. The generated masks are used downstream with Pix2Pix for synthetic data augmentation, ultimately improving segmentation model accuracy.

---

## Project Overview

| Item | Details |
|------|---------|
| **Base Model** | Progressive Growing of GANs (Karras et al., 2017) |
| **Task** | Generate synthetic segmentation masks of eye regions |
| **Training Dataset** | 2000 masks from the MOBIUS dataset |
| **Output Resolution** | Up to 256 × 256 (max_resl = 8 → 2⁸) |
| **Framework** | PyTorch |

---

## Repository Structure

```
pggan-pytorch-master/
├── config.py                  # All training hyper-parameters & dataset path
├── trainer.py                 # Main training loop (progressive growing logic)
├── network.py                 # Generator & Discriminator architectures
├── custom_layers.py           # Custom layers (equalized LR, pixel-wise norm, etc.)
├── dataloader.py              # Data loading & batch-size table per resolution
├── utils.py                   # Helper / utility functions
├── generate_interpolated.py   # Generate fake images via latent-space interpolation
├── tf_recorder.py             # TensorBoard logging utilities
├── requirements.txt           # Python dependencies
├── clean.sh                   # Script to clean generated files
│
├── Dataset/
│   └── 2000_mobius/
│       └── Images/            # Training masks (2000 MOBIUS masks)
│
└── repo/                      # ⬅ All saved results are stored here
    ├── save/                  # Generated images per resolution & grid snapshots
    │   ├── grid/              # Grid visualizations during training
    │   ├── resl_2/ … resl_9/  # Per-resolution generated samples
    ├── tensorboard/           # TensorBoard event logs
    │
    ├── save_results_Run_1.zip
    ├── save_results_Run_2.zip
    ├── save_results_Run_3.zip
    ├── save_results_Run_4.zip
    ├── save_results_Run_5.zip
    ├── save_results_Run_6.zip
    ├── save_results_Run_7.zip
    └── save_results_500.zip
```

---

## Saved Results (`repo/` folder)

All training outputs — generated mask images, model checkpoints, and TensorBoard logs — are saved inside the `repo/` directory.

### Live Results (`repo/save/`)
The most recent training run saves generated masks organised by resolution stage:

| Folder | Resolution | Description |
|--------|-----------|-------------|
| `resl_2` | 4 × 4 | Earliest low-res outputs |
| `resl_3` | 8 × 8 | — |
| `resl_4` | 16 × 16 | — |
| `resl_5` | 32 × 32 | — |
| `resl_6` | 64 × 64 | — |
| `resl_7` | 128 × 128 | — |
| `resl_8` | 256 × 256 | Final resolution outputs |
| `grid/` | Mixed | Grid snapshots showing multiple samples |

File naming convention: `<tick>_<phase>_G<val>_D<val>.jpg`
- **phase**: `init`, `gtrns` (generator transition), `gstab` (generator stabilisation), `dtrns` (discriminator transition), `dstab` (discriminator stabilisation), `final`

### Archived Runs (`.zip` files in `repo/`)

| Archive |
|---------|
| `save_results_Run_1.zip` |
| `save_results_Run_2.zip` |
| `save_results_Run_3.zip` |
| `save_results_Run_4.zip` |
| `save_results_Run_5.zip` |
| `save_results_Run_6.zip` |
| `save_results_Run_7.zip` |
| `save_results_500.zip` |

---

## How to Use

### 1. Prepare Dataset

Place your mask images inside a single folder. The training data directory should look like:

```
<train_data_root>/
    └── YourFolder/
        ├── mask_001.png
        ├── mask_002.png
        └── ...
```

For this project, the MOBIUS masks are used. *(Dataset not included — see [Download Datasets](../../README.md#download-datasets))*

### 2. Install Dependencies

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# Install requirements
pip install -r requirements.txt
```

> **Note:** The `requirements.txt` has been updated from the original repo to support newer versions of PyTorch, TensorFlow, and other libraries. All dependencies including `torch` and `torchvision` are now included in `requirements.txt`.

### 3. Configure Training

Edit `config.py` to set your parameters. Key settings used for this project:

```python
# Dataset path
--train_data_root   '<path_to>/Dataset/2000_mobius/Images'

# Training parameters (default config — 2000 MOBIUS masks)
--lr                0.001
--lr_decay          0.87
--max_resl          8          # 2^8 = 256×256 final output
--TICK              1000       # 1 tick = 1000 images
--trns_tick         20         # transition ticks per resolution
--stab_tick         20         # stabilisation ticks per resolution
--nz                512        # latent vector dimension
--ngf               512        # generator feature maps
--ndf               512        # discriminator feature maps
```

> **Note:** An alternative config for a smaller 500-mask dataset is included (commented out) in `config.py`, with a lower learning rate (`0.0005`), longer transition/stabilisation (`40`/`80` ticks), and `TICK=500`.

### 4. Run Training

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python trainer.py

# Multi-GPU (e.g. devices 0, 1, 2) — set n_gpu=3 in config.py
CUDA_VISIBLE_DEVICES=0,1,2 python trainer.py
```

Generated masks will be saved to `repo/save/` during training.

### 5. Monitor with TensorBoard

```bash
tensorboard --logdir repo/tensorboard --port 8888
```

### 6. Generate Interpolated Masks

After training, generate new masks via latent-space interpolation:

```bash
CUDA_VISIBLE_DEVICES=0 python generate_interpolated.py
```

---

## Acknowledgement

This implementation is forked from:
- [nashory/pggan-pytorch](https://github.com/nashory/pggan-pytorch) — MinchulShin ([@nashory](https://github.com/nashory))
- [tkarras/progressive_growing_of_gans](https://github.com/tkarras/progressive_growing_of_gans) (Official TF)

Contributors to the original repo: [@Djmcflush](https://github.com/Djmcflush), [@MakeDirtyCode](https://github.com/MakeDirtyCode), [@yuanzhaoYZ](https://github.com/yuanzhaoYZ), [@szupzp](https://github.com/szupzp)
