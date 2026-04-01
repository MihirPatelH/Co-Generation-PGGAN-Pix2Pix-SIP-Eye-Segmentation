import cv2
import os
from tqdm import tqdm

# --- CONFIGURATION ---
# Define the target size you want for all images
TARGET_SIZE = (400,300)  # (width, height)

# Define paths for your original and new datasets
# It's good practice to process both training and validation sets
sets_to_process = {
    "train": {
        "image_dir": "path/to/images",
        "mask_dir": "path/to/masks",
        "output_image_dir": "path/to/output/images",
        "output_mask_dir": "path/to/output/masks"
    },
    # "validation": {
    #     "image_dir": "",
    #     "mask_dir": "",
    #     "output_image_dir": "",
    #     "output_mask_dir": ""
    # }
}


# --------------------

def preprocess_dataset(image_dir, mask_dir, output_image_dir, output_mask_dir, target_size):
    """Resizes all images and bad_masks in a directory to a target size."""

    # Create output directories if they don't exist
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)

    image_files = sorted(os.listdir(image_dir))

    print(f"Processing {len(image_files)} files from {image_dir}...")
    for filename in tqdm(image_files):
        image_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)  # Assumes mask has the same filename

        # Read image and mask
        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path)

        if image is None or mask is None:
            print(f"Warning: Could not read image or mask for {filename}. Skipping.")
            continue

        # Resize image and mask
        # For the image, use a standard interpolation like INTER_AREA
        resized_image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

        # IMPORTANT: For the mask, use INTER_NEAREST to avoid creating new color values
        resized_mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

        # Save the new files
        cv2.imwrite(os.path.join(output_image_dir, filename), resized_image)
        cv2.imwrite(os.path.join(output_mask_dir, filename), resized_mask)


if __name__ == '__main__':
    for set_name, paths in sets_to_process.items():
        print(f"\n--- Starting preprocessing for '{set_name}' set ---")
        preprocess_dataset(
            paths["image_dir"],
            paths["mask_dir"],
            paths["output_image_dir"],
            paths["output_mask_dir"],
            TARGET_SIZE
        )
    print("\nPreprocessing complete!")