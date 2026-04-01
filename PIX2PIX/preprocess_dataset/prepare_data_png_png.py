# prepare_data.py (Version 4 - Mask as Input)
from PIL import Image
import os
import pathlib


def create_combined_images(source_path, dest_path):
    image_folder = os.path.join(source_path, 'Images')
    mask_folder = os.path.join(source_path, 'Masks')
    output_folder = dest_path

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created directory: {output_folder}")

    image_files = sorted(os.listdir(image_folder))
    print(f"Processing {len(image_files)} images from {source_path}...")

    for filename in image_files:
        if not filename.endswith('.png'):
            continue

        try:
            img_path = os.path.join(image_folder, filename)
            mask_path = os.path.join(mask_folder, filename)

            if not os.path.exists(mask_path):
                print(f"Warning: Mask not found for {filename}. Skipping.")
                continue

            img_real = Image.open(img_path).convert("RGB")
            img_mask = Image.open(mask_path).convert("RGB")

            combined_img = Image.new('RGB', (img_mask.width + img_real.width, img_real.height))

            # --- THIS IS THE ONLY CHANGE ---
            # Paste MASK on the LEFT (input)
            combined_img.paste(img_mask, (0, 0))
            # Paste real IMAGE on the RIGHT (ground truth)
            combined_img.paste(img_real, (img_mask.width, 0))
            # -----------------------------

            base_filename = pathlib.Path(filename).stem
            output_filename = f"{base_filename}.jpg"

            combined_img.save(os.path.join(output_folder, output_filename))
        except Exception as e:
            print(f"Error processing {filename}: {e}")


# --- Main Script ---
base_path = pathlib.Path('dataset_1_to_500/')

print("--- Processing Training Data ---")
create_combined_images(base_path / 'Training', base_path / 'train')

print("\n--- Processing Validation Data ---")
create_combined_images(base_path / 'Validation', base_path / 'test')

print("\nDataset preparation complete!")