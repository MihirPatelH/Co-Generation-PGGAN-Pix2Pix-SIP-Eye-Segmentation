import os
import shutil

def take_first_n_images(source_dir, dest_dir, n=1000):
    # 1. Create destination folder if it doesn't exist
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        print(f"Created directory: {dest_dir}")

    # 2. Get list of all files and sort them alphabetically
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    all_files = sorted([f for f in os.listdir(source_dir) if f.lower().endswith(valid_extensions)])

    # 3. Check if we have enough images
    if len(all_files) < n:
        print(f"Warning: Only {len(all_files)} images found. Copying all of them.")
        n = len(all_files)

    # 4. Take the first N files
    files_to_copy = all_files[:n]
    print(f"Copying first {n} images from {source_dir}...")

    # 5. Copy files to the new folder
    for i, file_name in enumerate(files_to_copy):
        src_path = os.path.join(source_dir, file_name)
        dst_path = os.path.join(dest_dir, file_name)
        shutil.copy(src_path, dst_path)

        if (i + 1) % 100 == 0:
            print(f"Progress: {i + 1}/{n} copied.")

    print(f"\nSuccess! The first {n} images are now in: {dest_dir}")


# --- SET YOUR PATHS HERE ---
SOURCE_FOLDER = "path/to/input/masks"
DESTINATION_FOLDER = "path/to/output/masks"

take_first_n_images(SOURCE_FOLDER, DESTINATION_FOLDER)