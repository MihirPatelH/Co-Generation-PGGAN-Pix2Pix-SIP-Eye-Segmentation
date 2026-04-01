# Image Preprocessing Scripts Summary

These scripts are designed to clean up and refine generated segmentation masks (Red, Green, Blue components) from PGGAN by  removing noise and fixing boundary issues.

## Generation 1

* **`pre_1.py`**: The baseline version. Isolates the largest overall object and restores the raw red/green/blue pixels inside it without altering their internal shapes.
* **`pre_2.py`**: Upgrades `pre_1.py` by adding **Internal Smoothing**. It smooths the jagged borders *between* the red, green, and blue components before layering them together.
* **`Preprocessing.py`**: The final, heavily tuned version of `pre_1.py` and `pre_2.py`. It uses identical logic to `pre_2.py` but increases the internal smoothing strength to aggressively fix lingering noise.

## Generation 2
* **`preprocessing_2.py`**: Changes the approach completely. Instead of finding one massive object, it extracts Red, Green, and Blue individually and keeps only the largest blob for **each color separately**. It then dilates them so they touch, ensuring no black gaps or disconnected noise islands exist.

## Generation 3
* **`preprocessing_3.py`**: Designed for extremely messy or corrupted GAN outputs. It uses a **circular vignette mask** to black-out square corners and frame noise. It applies "organic smoothing" (Gaussian blur + thresholding) for rounded shapes, and implements a fail-safe to delete corrupted masks where a single color covers >90% of the image.
