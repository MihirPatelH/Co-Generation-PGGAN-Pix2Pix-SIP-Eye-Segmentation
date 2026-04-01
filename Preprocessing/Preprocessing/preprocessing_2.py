import cv2
import numpy as np
import os
from glob import glob

# ==============================================================================
# --- FINAL TUNED PARAMETERS ---
# ==============================================================================

# --- 1. Border Cleaning ---
BORDER_CUT = 20

# --- 2. HSV Color Ranges ---
LOWER_RED_1 = np.array([0, 60, 50])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 60, 50])
UPPER_RED_2 = np.array([180, 255, 255])

LOWER_GREEN = np.array([35, 60, 50])
UPPER_GREEN = np.array([90, 255, 255])

LOWER_BLUE = np.array([95, 60, 50])
UPPER_BLUE = np.array([135, 255, 255])

# --- 3. Output Colors ---
TARGET_RED = np.array([0, 0, 255], dtype=np.uint8)
TARGET_GREEN = np.array([0, 255, 0], dtype=np.uint8)
TARGET_BLUE = np.array([255, 0, 0], dtype=np.uint8)


# ==============================================================================
# --- CORE LOGIC ---
# ==============================================================================

def keep_largest_blob(mask):
    """
    Finds all disconnected shapes (islands) in a mask.
    Keeps ONLY the largest one (The Eye Part) and deletes the others (Noise).
    """
    # Find contours (shapes)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return mask  # If empty, return empty

    # Identify the largest contour by area
    largest_contour = max(contours, key=cv2.contourArea)

    # Create a clean mask and draw ONLY the largest contour
    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    return clean_mask


def process_image(image):
    h, w = image.shape[:2]

    # --- Step 0: Border Cut ---
    image[:BORDER_CUT, :] = 0
    image[h - BORDER_CUT:, :] = 0
    image[:, :BORDER_CUT] = 0
    image[:, w - BORDER_CUT:] = 0

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --- Step 1: Raw Color Detection ---
    red_raw = cv2.inRange(hsv_image, LOWER_RED_1, UPPER_RED_1) | cv2.inRange(hsv_image, LOWER_RED_2, UPPER_RED_2)
    green_raw = cv2.inRange(hsv_image, LOWER_GREEN, UPPER_GREEN)
    blue_raw = cv2.inRange(hsv_image, LOWER_BLUE, UPPER_BLUE)

    # --- Step 2: "ISLAND FILTERING" (The Fix) ---
    # We clean each color INDEPENDENTLY.
    # The Blue Noise on the edge of the eye is NOT connected to the Blue Pupil.
    # So 'keep_largest_blob' will delete the noise and keep the pupil.

    red_clean = keep_largest_blob(red_raw)
    green_clean = keep_largest_blob(green_raw)
    blue_clean = keep_largest_blob(blue_raw)

    # --- Step 3: Gap Filling ---
    # Now that we have clean shapes, we dilate them slightly so they touch each other.
    # This prevents black lines between the Red, Green, and Blue parts.
    fill_kernel = np.ones((4, 4), np.uint8)  # Slightly larger kernel for solid connection

    red_final = cv2.dilate(red_clean, fill_kernel, iterations=1)
    green_final = cv2.dilate(green_clean, fill_kernel, iterations=1)
    blue_final = cv2.dilate(blue_clean, fill_kernel, iterations=1)

    # --- Step 4: Layering ---
    final_image = np.zeros_like(image)

    # Order matters: Red (Bottom) -> Green -> Blue (Top)
    final_image[red_final > 0] = TARGET_RED
    final_image[green_final > 0] = TARGET_GREEN
    final_image[blue_final > 0] = TARGET_BLUE

    return final_image


def run_folder_processing(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    print(f"Processing images from '{input_folder}'...")
    print(f"Saving cleaned PNGs to '{output_folder}'...")

    image_paths = glob(os.path.join(input_folder, '*.*'))
    valid_extensions = ['.jpg', '.jpeg', '.png', '.tif', '.bmp']
    image_paths = [p for p in image_paths if os.path.splitext(p)[1].lower() in valid_extensions]

    processed_count = 0
    for path in image_paths:
        try:
            filename = os.path.basename(path)
            img = cv2.imread(path)
            if img is None: continue

            cleaned_image = process_image(img)

            new_filename = os.path.splitext(filename)[0] + '.png'
            output_path = os.path.join(output_folder, new_filename)
            cv2.imwrite(output_path, cleaned_image)
            processed_count += 1

            if processed_count % 50 == 0:
                print(f"Processed {processed_count} images...")

        except Exception as e:
            print(f"Error on {filename}: {e}")

    print(f"\n✨ Done! Processed {processed_count} images.")


# ==============================================================================
# --- EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    GAN_IMAGES_FOLDER = r"path/to/input/masks"
    OUTPUT_FOLDER = r"path/to/output/masks"

    run_folder_processing(GAN_IMAGES_FOLDER, OUTPUT_FOLDER)