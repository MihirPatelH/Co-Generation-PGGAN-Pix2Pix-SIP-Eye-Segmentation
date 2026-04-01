# Dataset Management & Resizing Scripts Summary

These scripts handle the logistics of preparing your dataset for training, including file naming, integrity validation, curation, and dimensions.

## Dataset Checking & Organization
* **`dataset_checker.py`**: Validates a dataset directory structure. It ensures every image file has a perfectly matching mask file by name, and prints a list of any orphaned images or masks.
* **`Name.py`**: Safely renames all target images in a folder to a sequential numeric format (e.g., `1.png`, `2.png`) and copies them to a new destination, ensuring a clean naming convention.
* **`combine_img_based_on_names.py`**: A restoration script. It checks a "Main" folder for a sequence of numbered images. If any numbers are missing, it attempts to find and restore them from a specified "Secondary/Backup" folder.
* **`seprate_images.py`**: A curation tool that quickly copies the first *N* alphabetically sorted images from a large source folder into a new destination folder to create a smaller subsample.

## Image Resizing
* **`Resize_Images/Dataset_Resize.py`**: Resizes all images and masks in paired train/validation directories to a specific target size (e.g., 400x300). Crucially, it uses `INTER_NEAREST` interpolation for masks to prevent generating new, invalid color values along the borders.
* **`Resize_Images/One_folder_resize.py`**: A streamlined version of the resizing script that targets only a single folder of masks, ensuring strict nearest-neighbor interpolation is maintained.
