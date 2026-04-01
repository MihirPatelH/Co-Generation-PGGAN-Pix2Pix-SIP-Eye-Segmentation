# prepare_data.py (Version 5 - Handles mixed extensions: .jpg images and .png masks)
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

    for image_filename in image_files:
        # CHANGE 1: Accept both .jpg and .png for source images.
        if not (image_filename.lower().endswith('.jpg') or image_filename.lower().endswith('.png')):
            continue

        try:
            # Get the base filename without any extension (e.g., "image_01")
            base_filename = pathlib.Path(image_filename).stem

            # CHANGE 2: Construct the mask filename by adding the .png extension.
            mask_filename = f"{base_filename}.png"

            img_path = os.path.join(image_folder, image_filename)
            mask_path = os.path.join(mask_folder, mask_filename)

            if not os.path.exists(mask_path):
                print(f"Warning: Mask '{mask_filename}' not found for image '{image_filename}'. Skipping.")
                continue

            img_real = Image.open(img_path).convert("RGB")
            img_mask = Image.open(mask_path).convert("RGB")

            # Ensure both images are the same size before combining, resizing if necessary
            if img_real.size != img_mask.size:
                print(f"Warning: Resizing mask for {base_filename} to match image size.")
                img_mask = img_mask.resize(img_real.size)

            combined_img = Image.new('RGB', (img_mask.width + img_real.width, img_real.height))

            # Paste MASK on the LEFT (input)
            combined_img.paste(img_mask, (0, 0))
            # Paste real IMAGE on the RIGHT (ground truth)
            combined_img.paste(img_real, (img_mask.width, 0))

            output_filename = f"{base_filename}.jpg"
            combined_img.save(os.path.join(output_folder, output_filename))
        except Exception as e:
            print(f"Error processing {image_filename}: {e}")


# --- Main Script ---
base_path = pathlib.Path('SBVPI_training/')

print("--- Processing Training Data ---")
create_combined_images(base_path / 'Training', base_path / 'train')

print("\n--- Processing Validation Data ---")
create_combined_images(base_path / 'Validation', base_path / 'test')

print("\nDataset preparation complete!")