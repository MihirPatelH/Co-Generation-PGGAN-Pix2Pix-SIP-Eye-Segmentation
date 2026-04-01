# Evaluation & Metrics Scripts Summary

These scripts evaluate the quality, realism, and structural accuracy of the generated synthetic images and masks compared to real datasets.

* **`FID.py`**: Calculates the **Frechet Inception Distance (FID)** score. It compares a folder of real images to a folder of generated images to evaluate the overall realism and visual quality of the generated dataset using an Inception network. {Lower is better. A score closer to 0 means the generated images are highly realistic and their distribution perfectly matches the original dataset.}
* **`mask_matrices.py`**: A comprehensive evaluation suite for masks. It calculates multiple specific metrics:
  * **Precision (Quality)** & **Recall (Diversity)** for Distributions (PRD) using Hu Moments. {Higher is better. Closer to 1.0000 means the quality and diversity of the generated masks perfectly match the real dataset.}
  * **Average Symmetric Surface Distance (ASSD)** to map edge/boundary errors between shapes. {Lower is better. Closer to 0 pixels means the edges and contours of the generated structures perfectly align with the real structures.}
  * **Masked SSIM** and **Multi-Scale SSIM** to measure structural similarity between probability heatmaps. {Higher is better. Closer to 1.0000 means the structural shape and layout are essentially identical.}
