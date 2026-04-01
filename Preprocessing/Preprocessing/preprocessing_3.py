import cv2
import numpy as np
import os
from glob import glob

# ==============================================================================
# --- PARAMETERS ---
# ==============================================================================

# --- 1. Focus Mask (Vignette) ---
# We force the corners to black.
# 0.85 means we keep the inner 85% of the image circle.
VIGNETTE_RADIUS_RATIO = 0.85

# --- 2. Smoothing (The "Organic" Fix) ---
# We blur the mask to round off jagged corners, then threshold it back.
# Higher = Smoother/Rounder shapes.
BLUR_KERNEL_SIZE = (15, 15)

# --- 3. Bad Data Guard ---
# If a single color covers > 90% of the image, it's a failure (solid block).
MAX_COLOR_COVERAGE = 0.90

# --- 4. HSV Color Ranges ---
LOWER_RED_1 = np.array([0, 60, 50])
UPPER_RED_1 = np.array([10, 255, 255])
LOWER_RED_2 = np.array([170, 60, 50])
UPPER_RED_2 = np.array([180, 255, 255])

LOWER_GREEN = np.array([35, 60, 50])
UPPER_GREEN = np.array([90, 255, 255])

LOWER_BLUE = np.array([85, 50, 50])
UPPER_BLUE = np.array([145, 255, 255])

# --- Output Colors ---
TARGET_RED = np.array([0, 0, 255], dtype=np.uint8)
TARGET_GREEN = np.array([0, 255, 0], dtype=np.uint8)
TARGET_BLUE = np.array([255, 0, 0], dtype=np.uint8)


# ==============================================================================
# --- CORE LOGIC ---
# ==============================================================================

def apply_circular_vignette(image):
    """
    Creates a black circular mask around the center.
    Everything outside the circle becomes black.
    Great for removing square frames and corner noise.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    center = (int(w // 2), int(h // 2))
    radius = int(min(h, w) * VIGNETTE_RADIUS_RATIO / 2)

    cv2.circle(mask, center, radius, (255, 255, 255), -1)

    # Apply mask to image
    result = cv2.bitwise_and(image, image, mask=mask)
    return result


def smooth_organic(mask):
    """
    Rounds off jagged edges using Gaussian Blur + Thresholding.
    """
    if cv2.countNonZero(mask) == 0: return mask

    # 1. Blur edges
    blurred = cv2.GaussianBlur(mask, BLUR_KERNEL_SIZE, 0)

    # 2. Sharpen back to binary (cutoff at 127)
    _, smoothed = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    return smoothed


def get_largest_blob(mask, total_pixels):
    """
    Keeps largest blob, BUT returns empty if it's too big (Solid Block Failure).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return np.zeros_like(mask)

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    # Guard: If blob is huge (e.g. > 90% of image), it's a failure.
    if area > (total_pixels * MAX_COLOR_COVERAGE):
        return np.zeros_like(mask)

    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
    return clean


def get_smart_blue_blob(blue_mask, anchor_mask, total_pixels):
    """Finds pupil overlapping with anchor, with size safeguards."""
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return np.zeros_like(blue_mask)

    best_contour = None
    max_area = -1

    for cnt in contours:
        # Safety: Ignore massive blue blocks
        if cv2.contourArea(cnt) > (total_pixels * MAX_COLOR_COVERAGE): continue

        temp = np.zeros_like(blue_mask)
        cv2.drawContours(temp, [cnt], -1, 255, thickness=cv2.FILLED)
        overlap = cv2.bitwise_and(temp, anchor_mask)

        if cv2.countNonZero(overlap) > 0:
            area = cv2.contourArea(cnt)
            if area > max_area:
                max_area = area
                best_contour = cnt

    if best_contour is not None:
        clean = np.zeros_like(blue_mask)
        cv2.drawContours(clean, [best_contour], -1, 255, thickness=cv2.FILLED)
        return clean
    else:
        return np.zeros_like(blue_mask)


def process_image(image):
    h, w = image.shape[:2]
    total_pixels = h * w

    # --- Step 0: Vignette Filter (Kill Frames/Corners) ---
    image = apply_circular_vignette(image)

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --- Step 1: Raw Color Detection ---
    red_raw = cv2.inRange(hsv_image, LOWER_RED_1, UPPER_RED_1) | cv2.inRange(hsv_image, LOWER_RED_2, UPPER_RED_2)
    green_raw = cv2.inRange(hsv_image, LOWER_GREEN, UPPER_GREEN)
    blue_raw = cv2.inRange(hsv_image, LOWER_BLUE, UPPER_BLUE)

    # --- Step 2: Organic Smoothing (Fix Jagged Edges) ---
    red_smooth = smooth_organic(red_raw)
    green_smooth = smooth_organic(green_raw)
    blue_smooth = smooth_organic(blue_raw)

    # --- Step 3: Logic & Filtering ---
    red_final_mask = get_largest_blob(red_smooth, total_pixels)
    green_final_mask = get_largest_blob(green_smooth, total_pixels)

    # Create Anchor
    anchor_mask = cv2.bitwise_or(red_final_mask, green_final_mask)
    anchor_mask = cv2.dilate(anchor_mask, np.ones((5, 5), np.uint8), iterations=1)

    blue_final_mask = get_smart_blue_blob(blue_smooth, anchor_mask, total_pixels)

    # --- Step 4: Final Layering ---
    # Slight dilation to ensure no black gaps between layers
    gap_kernel = np.ones((3, 3), np.uint8)
    red_layer = cv2.dilate(red_final_mask, gap_kernel, iterations=1)
    green_layer = cv2.dilate(green_final_mask, gap_kernel, iterations=1)
    blue_layer = cv2.dilate(blue_final_mask, gap_kernel, iterations=1)

    final_image = np.zeros_like(image)
    # Order: Red (Bottom) -> Green -> Blue (Top)
    final_image[red_layer > 0] = TARGET_RED
    final_image[green_layer > 0] = TARGET_GREEN
    final_image[blue_layer > 0] = TARGET_BLUE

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