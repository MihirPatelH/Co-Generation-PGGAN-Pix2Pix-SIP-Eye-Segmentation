
import os
import shutil
import re


def numerical_sort(filename):
    """Extract numbers from filename for natural sorting."""
    nums = re.findall(r'\d+', filename)
    return int(nums[0]) if nums else -1


def rename_and_save_images(src_folder, dest_folder, start_num=1, extension=".jpg"):
    """
    Rename all images in a folder to sequential numbers (based on numeric order)
    and save them to another folder.
    """
    os.makedirs(dest_folder, exist_ok=True)

    # 1. Define valid image extensions to look for
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    # 2. Filter files: Must be a file, must have valid extension, must not start with '.'
    files = [
        f for f in os.listdir(src_folder)
        if os.path.isfile(os.path.join(src_folder, f))
           and f.lower().endswith(valid_extensions)
           and not f.startswith('.')  # This explicitly ignores .DS_Store
    ]

    files.sort(key=numerical_sort)

    for i, filename in enumerate(files, start=start_num):
        old_path = os.path.join(src_folder, filename)
        new_name = f"{i}{extension}"
        new_path = os.path.join(dest_folder, new_name)

        shutil.copy(old_path, new_path)
        print(f"Copied & Renamed: {filename} -> {new_name}")


# Example usage:
src_folder = "path/to/input/masks"
dest_folder = "path/to/output/masks"

# Note: I changed extension to .jpg below since you mentioned your files are JPGs
rename_and_save_images(src_folder, dest_folder, start_num=708, extension=".png")