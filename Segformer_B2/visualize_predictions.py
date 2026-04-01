import os
import cv2
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from transformers import SegformerForSemanticSegmentation
import torch.nn.functional as F

# ----- Define color decoding -----
def decode_segmentation(mask):
    color_map = {
        0: [0, 0, 0],        # background
        1: [255, 0, 0],      # sclera
        2: [0, 255, 0],      # iris
        3: [0, 0, 255],      # pupil
    }
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in color_map.items():
        color_mask[mask == cls] = color
    return color_mask

# ----- Preprocessing -----
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])
    return transform(image)

# ----- RGB mask to class index -----
def rgb_mask_to_class(mask):
    label_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
    label_mask[np.all(mask == [0, 0, 0], axis=-1)] = 0  # background
    label_mask[np.all(mask == [255, 0, 0], axis=-1)] = 1  # sclera
    label_mask[np.all(mask == [0, 255, 0], axis=-1)] = 2  # iris
    label_mask[np.all(mask == [0, 0, 255], axis=-1)] = 3  # pupil
    return label_mask

# ----- Run inference on 5 random images -----
def run_visualization(image_dir, mask_dir, model_path="segformer-eye-segmentation", save_dir="comparison_results"):
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegformerForSemanticSegmentation.from_pretrained(model_path).to(device)
    model.eval()

    image_names = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))])
    selected = random.sample(image_names, min(6, len(image_names)))

    for name in selected:
        img_path = os.path.join(image_dir, name)
        mask_path = os.path.join(mask_dir, name)

        # Load raw image and GT mask
        raw = cv2.imread(img_path)
        raw_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        gt_rgb = cv2.imread(mask_path)
        gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_BGR2RGB)

        # Convert GT to label map and resize
        gt_label = rgb_mask_to_class(gt_rgb)
        gt_color = decode_segmentation(gt_label)

        # Predict
        input_tensor = preprocess_image(raw_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(pixel_values=input_tensor).logits
            output = F.interpolate(output, size=raw_rgb.shape[:2], mode='bilinear', align_corners=False)
            pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()
            pred_color = decode_segmentation(pred)

        # Plot & save
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(raw_rgb)
        axes[0].set_title("Raw Image")
        axes[1].imshow(gt_color)
        axes[1].set_title("Ground Truth")
        axes[2].imshow(pred_color)
        axes[2].set_title("SegFormer")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"compare_{name}")
        plt.savefig(save_path)
        plt.close()

    print(f"Results saved in '{save_dir}'.")

# ----- Run Example -----
if __name__ == "__main__":
    run_visualization(
        image_dir="DATASETS/SBVPI_Dataset_400x300/all_images",     # raw images folder
        mask_dir="",       # RGB GT masks
        model_path="segformer-b2-eye-segmentation_2000_mobius_best_model",        # trained model folder
        save_dir="SBVPI_Masks_generated_on_Mobius_trained_segformer/comparison_results_B2"  # output dir
    )
