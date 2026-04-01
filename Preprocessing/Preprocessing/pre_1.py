import cv2
import numpy as np
import os
from glob import glob

# ==============================================================================
# --- TUNE YOUR PARAMETERS HERE ---
# ==============================================================================

# --- 1. Color Definitions (same as before) ---
TARGET_RED = np.array([0, 0, 255], dtype=np.uint8)
TARGET_GREEN = np.array([0, 255, 0], dtype=np.uint8)
TARGET_BLUE = np.array([255, 0, 0], dtype=np.uint8)

# HSV Color Ranges to detect
# Adjust S and V lower bounds to catch faded/darker colors if necessary.
LOWER_RED_1 = np.array([0, 70, 50])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 70, 50])
UPPER_RED_2 = np.array([179, 255, 255])

LOWER_GREEN = np.array([35, 50, 50])
UPPER_GREEN = np.array([90, 255, 255])

LOWER_BLUE = np.array([95, 50, 50])
UPPER_BLUE = np.array([135, 255, 255])

# --- 2. Post-processing (Optional smoothing of the final large object) ---
# This is applied *after* isolating the largest object.
# Use to smooth the edges of the main object if they are still jagged.
# Must be an odd number. Set to 0 or 1 to disable.
FINAL_SMOOTHING_STRENGTH = 5


# ==============================================================================

def process_image_isolate_largest(image):
    """
    Isolates the largest colored component and re-colors it.
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width, _ = image.shape

    # --- Step 1: Generate initial bad_masks for all colors ---
    red_mask1 = cv2.inRange(hsv_image, LOWER_RED_1, UPPER_RED_1)
    red_mask2 = cv2.inRange(hsv_image, LOWER_RED_2, UPPER_RED_2)
    red_mask = red_mask1 + red_mask2

    green_mask = cv2.inRange(hsv_image, LOWER_GREEN, UPPER_GREEN)
    blue_mask = cv2.inRange(hsv_image, LOWER_BLUE, UPPER_BLUE)

    # --- Step 2: Combine all color bad_masks into a single foreground mask ---
    combined_foreground_mask = red_mask | green_mask | blue_mask

    # --- Step 3: Find Connected Components and keep only the largest one ---
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_foreground_mask, 8, cv2.CV_32S)

    largest_component_mask = np.zeros_like(combined_foreground_mask)
    if num_labels > 1:  # Check if there's at least one foreground component
        # Find the label of the largest component (excluding the background label 0)
        max_area = 0
        largest_label = 0
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > max_area:
                max_area = stats[i, cv2.CC_STAT_AREA]
                largest_label = i

        # Create a mask for only the largest component
        largest_component_mask[labels == largest_label] = 255
    else:
        # If no foreground components, or only background, return a black image
        return np.zeros_like(image)

    # --- Step 4: Optional: Smooth the edges of the largest component ---
    if FINAL_SMOOTHING_STRENGTH > 1:
        kernel = np.ones((FINAL_SMOOTHING_STRENGTH, FINAL_SMOOTHING_STRENGTH), np.uint8)
        # Apply opening to remove any small protrusions
        largest_component_mask = cv2.morphologyEx(largest_component_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        # Apply closing to fill small holes and smooth contours
        largest_component_mask = cv2.morphologyEx(largest_component_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # --- Step 5: Re-apply original color rules to only the largest component ---
    # Create a completely black output image
    final_output_image = np.zeros_like(image)

    # Apply red where the original red mask overlaps with the largest component
    final_output_image[(red_mask > 0) & (largest_component_mask > 0)] = TARGET_RED

    # Apply green where the original green mask overlaps with the largest component
    final_output_image[(green_mask > 0) & (largest_component_mask > 0)] = TARGET_GREEN

    # Apply blue where the original blue mask overlaps with the largest component
    final_output_image[(blue_mask > 0) & (largest_component_mask > 0)] = TARGET_BLUE

    return final_output_image


def run_folder_processing(input_folder, output_folder):
    """Main function to process all images in a folder."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")

    image_paths = glob(os.path.join(input_folder, '*.*'))
    valid_extensions = ['.jpg', '.jpeg', '.png']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_extensions]

    if not image_paths:
        print(f"No images found in the input folder: {input_folder}")
        return

    print(f"\nFound {len(image_paths)} images to process.")

    for path in image_paths:
        filename = os.path.basename(path)
        print(f"Processing: {filename}...")
        gan_image = cv2.imread(path)
        if gan_image is None: continue

        cleaned_isolated_image = process_image_isolate_largest(gan_image)

        new_filename = os.path.splitext(filename)[0] + '.png'
        output_path = os.path.join(output_folder, new_filename)
        cv2.imwrite(output_path, cleaned_isolated_image)

    print("\nProcessing complete! Isolated and cleaned images are in the output folder.")


# ==============================================================================
# --- MAIN EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    GAN_IMAGES_FOLDER = "path/to/input/masks"
    OUTPUT_FOLDER = "path/to/output/masks"
    run_folder_processing(GAN_IMAGES_FOLDER, OUTPUT_FOLDER)