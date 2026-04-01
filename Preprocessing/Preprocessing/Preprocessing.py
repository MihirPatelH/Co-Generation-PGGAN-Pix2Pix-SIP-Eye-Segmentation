import cv2
import numpy as np
import os
from glob import glob

# ==============================================================================
# --- FINAL TUNED PARAMETERS ---
# ==============================================================================

# --- 1. Internal Smoothing for Color Boundaries ---
# Increased to 9 to handle the final minor noise on outlier images.
# This cleans the individual shapes of red, green, and blue *inside* the main object.
INTERNAL_SMOOTHING_STRENGTH = 9

# --- 2. Overall Object Smoothing ---
# This smooths the outer edge of the *entire* eye structure.
# Can be adjusted if the main object's outer border is rough.
OVERALL_SHAPE_SMOOTHING = 5

# --- 3. Color Definitions ---
TARGET_RED = np.array([0, 0, 255], dtype=np.uint8)
TARGET_GREEN = np.array([0, 255, 0], dtype=np.uint8)
TARGET_BLUE = np.array([255, 0, 0], dtype=np.uint8)

# --- 4. HSV Color Ranges to Detect ---
LOWER_RED_1 = np.array([0, 70, 50])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 70, 50])
UPPER_RED_2 = np.array([179, 255, 255])
LOWER_GREEN = np.array([35, 50, 50])
UPPER_GREEN = np.array([90, 255, 255])
LOWER_BLUE = np.array([95, 50, 50])
UPPER_BLUE = np.array([135, 255, 255])


# ==============================================================================
# --- CORE LOGIC (No changes needed below) ---
# ==============================================================================

def smooth_mask(mask, kernel_size):
    """Applies morphological opening and closing to smooth a mask."""
    if kernel_size <= 1:
        return mask
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    # Opening removes noise/spikes, Closing fills holes/gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def process_image(image):
    """Isolates the largest component, then cleans and layers the internal colors."""
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --- Step 1: Get raw bad_masks for each color ---
    red_mask1 = cv2.inRange(hsv_image, LOWER_RED_1, UPPER_RED_1)
    red_mask2 = cv2.inRange(hsv_image, LOWER_RED_2, UPPER_RED_2)
    red_raw_mask = red_mask1 | red_mask2
    green_raw_mask = cv2.inRange(hsv_image, LOWER_GREEN, UPPER_GREEN)
    blue_raw_mask = cv2.inRange(hsv_image, LOWER_BLUE, UPPER_BLUE)

    # --- Step 2: Isolate the largest component to define our working area ---
    combined_mask = red_raw_mask | green_raw_mask | blue_raw_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined_mask, 8, cv2.CV_32S)

    if num_labels <= 1: return np.zeros_like(image)  # Return black if no object found

    # Find the largest component (ignoring background label 0)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    main_object_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    # Smooth the overall outer shape of the object
    main_object_mask = smooth_mask(main_object_mask, OVERALL_SHAPE_SMOOTHING)

    # --- Step 3: Clean each color mask individually *within* the main object ---
    # We apply the powerful internal smoothing here.
    blue_cleaned = smooth_mask(blue_raw_mask & main_object_mask, INTERNAL_SMOOTHING_STRENGTH)
    green_cleaned = smooth_mask(green_raw_mask & main_object_mask, INTERNAL_SMOOTHING_STRENGTH)
    red_cleaned = smooth_mask(red_raw_mask & main_object_mask, INTERNAL_SMOOTHING_STRENGTH)

    # --- Step 4: Create the final image with layering to ensure clean borders ---
    final_image = np.zeros_like(image)
    # Layering order: Red -> Green -> Blue (drawing the innermost color last)
    final_image[red_cleaned > 0] = TARGET_RED
    final_image[green_cleaned > 0] = TARGET_GREEN
    final_image[blue_cleaned > 0] = TARGET_BLUE

    return final_image


def run_folder_processing(input_folder, output_folder):
    """Main function to process all images in a folder."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    print(f"Processing images from '{input_folder}'...")
    print(f"Saving cleaned images to '{output_folder}'...")

    image_paths = glob(os.path.join(input_folder, '*.*'))
    valid_extensions = ['.jpg', '.jpeg', '.png']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_extensions]

    if not image_paths:
        print("No images found in the input folder.")
        return

    for path in image_paths:
        filename = os.path.basename(path)
        gan_image = cv2.imread(path)
        if gan_image is None: continue

        cleaned_image = process_image(gan_image)

        new_filename = os.path.splitext(filename)[0] + '.png'
        output_path = os.path.join(output_folder, new_filename)
        cv2.imwrite(output_path, cleaned_image)

    print("\nProcessing complete!")


# ==============================================================================
# --- MAIN EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    # --- UPDATE THESE FOLDER NAMES IF NEEDED ---
    GAN_IMAGES_FOLDER = "path/to/input/masks"
    OUTPUT_FOLDER = "path/to/output/masks"

    run_folder_processing(GAN_IMAGES_FOLDER, OUTPUT_FOLDER)