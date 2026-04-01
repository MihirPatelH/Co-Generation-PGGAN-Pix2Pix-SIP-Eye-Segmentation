
import torch
import random
import numpy as np
from torch_fidelity import calculate_metrics

# --- 4. Random Seeds (Set these at the start) ---
SEED = 42
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

if __name__ == '__main__':
    real_images_path = "path/to/real/images"
    generated_images_path = "path/to/generated/images"

    metrics_dict = calculate_metrics(
        input1=real_images_path,
        input2=generated_images_path,
        cuda=torch.cuda.is_available(),
        fid=True,
        verbose=True,

        # --- 1. Number of Samples ---
        # Limits both datasets to the first N images found
        # (remove this line to use all images)
        samples_find_deep=5000,

        # --- 2. Inception Implementation ---
        # 'inception-v3-compat' is the default (matches TF)
        # 'inception-v3-torchvision' uses the standard PyTorch one
        feature_extractor='inception-v3-compat',

        # --- 3. Resizing ---
        # You can specify the interpolation mode (bilinear, bicubic, nearest)
        # However, torch-fidelity usually handles this internally based on the extractor.
        # If you need specific resizing, it's best to resize images
        # BEFORE saving them to the folder.

        # --- 4. Random Seed (Library specific) ---
        rng_seed=SEED
    )

    print(f"FID Score: {metrics_dict['frechet_inception_distance']:.4f}")