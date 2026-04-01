import os

def check_image_mask_pairs(image_folder, mask_folder):
    """
    Check if all images have corresponding bad_masks with the same filename.
    """
    image_files = set(os.listdir(image_folder))
    mask_files = set(os.listdir(mask_folder))

    # Check images without bad_masks
    missing_masks = [f for f in image_files if f not in mask_files]

    # Check bad_masks without images
    missing_images = [f for f in mask_files if f not in image_files]

    if not missing_masks and not missing_images:
        print("✅ All images and bad_masks are perfectly matched!")
    else:
        if missing_masks:
            print("⚠️ Images without bad_masks:")
            for f in missing_masks:
                print("   ", f)

        if missing_images:
            print("⚠️ Masks without images:")
            for f in missing_images:
                print("   ", f)


# Example usage
image_folder = "path/to/images"
mask_folder = "path/to/masks"

check_image_mask_pairs(image_folder, mask_folder)
