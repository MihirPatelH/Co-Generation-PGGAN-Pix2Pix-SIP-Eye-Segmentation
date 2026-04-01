import cv2
import os
from glob import glob
from tqdm import tqdm

# --- 1. CONFIGURATION ---

# Folder with your original .png bad_masks
INPUT_MASK_FOLDER = "path/to/input/masks"

# Folder to save the resized bad_masks
OUTPUT_MASK_FOLDER = "path/to/output/masks"

# Your desired size (width, height)
TARGET_SIZE = (400,300 )


# --- 2. SCRIPT LOGIC ---

def resize_mask_folder(input_dir, output_dir, size):
    """
    Resizes all bad_masks from one folder to another.
    """
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # --- THIS IS THE FIX ---
    # Find all .png files in the input directory.
    search_path = os.path.join(input_dir, '*.png')
    mask_files = glob(search_path)

    if not mask_files:
        print(f"--- WARNING ---")
        print(f"No .png files were found in: '{input_dir}'")
        print("Please check the INPUT_MASK_FOLDER path.")
        return

    print(f"Found {len(mask_files)} bad_masks. Resizing to {size}...")

    for mask_path in tqdm(mask_files):
        # Read the mask
        mask = cv2.imread(mask_path)

        if mask is None:
            print(f"Warning: Could not read {mask_path}. Skipping.")
            continue

        # --- IMPORTANT ---
        # Use INTER_NEAREST for bad_masks to ensure pixel values
        # (like 0 and 255) are not averaged.
        resized_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

        # Get the original filename (e.g., "1.png")
        filename = os.path.basename(mask_path)

        # Define the output path (keeps the .png extension)
        output_path = os.path.join(output_dir, filename)

        # Save the resized mask
        cv2.imwrite(output_path, resized_mask)


if __name__ == "__main__":
    resize_mask_folder(INPUT_MASK_FOLDER, OUTPUT_MASK_FOLDER, TARGET_SIZE)
    print("\nMask resizing complete!")
    print(f"Saved to: {OUTPUT_MASK_FOLDER}")