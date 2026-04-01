import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F
from tqdm import tqdm

# --- 1. CONFIGURATION ---
# ⬇️ Change these paths to match your setup
MODEL_PATH = "segformer-b2-eye-segmentation_Mobius_500"
IMAGE_DIR = "DATASETS/SBVPI_Dataset_400x300/all_images"  # Folder with new images for inference
OUTPUT_DIR = "SBVPI_Masks_generated_on_Mobius_trained_segformer/SBVPI_masks"  # Where to save the predicted masks

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 1  # Adjust based on your GPU memory
# -------------------------


# Define the colors for each class, matching your training script
# 0: background, 1: sclera, 2: iris, 3: pupil
CLASS_COLORS = [
    [0, 0, 0],  # Background
    [255, 0, 0],  # Sclera
    [0, 255, 0],  # Iris
    [0, 0, 255]  # Pupil
]


# --- 2. INFERENCE-ONLY DATASET ---
# This dataset is simpler: it only loads images (no masks)
# It also passes along the original filename and shape for saving
class InferenceDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if
                            f.endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Could not read image {image_path}. Skipping.")
            return None

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Store original info
        original_shape = image.shape[:2]  # (height, width)
        original_filename = os.path.basename(image_path)

        # Apply transforms (resize, normalize, ToTensor)
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, original_filename, original_shape


# --- 3. INFERENCE-ONLY TRANSFORMS ---
# No random augmentations like HorizontalFlip.
# Must match the validation/training transforms otherwise.
def get_inference_transforms():
    return A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2()
    ])


# --- 4. MASK-TO-COLOR FUNCTION ---
# Converts the model's 0,1,2,3 output back to a color image
def convert_to_color_mask(pred_mask, class_colors):
    # Create an empty RGB image
    color_mask = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)

    # Apply colors based on class index
    for class_index, color in enumerate(class_colors):
        color_mask[pred_mask == class_index] = color

    return color_mask


# --- 5. MAIN INFERENCE FUNCTION ---
def run_inference():
    print(f"Using device: {DEVICE}")
    print(f"Loading model from: {MODEL_PATH}")

    # Load the trained model
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()

    # Set up the dataset and dataloader
    inference_transforms = get_inference_transforms()
    dataset = InferenceDataset(IMAGE_DIR, transform=inference_transforms)

    # Custom collate_fn to filter out None values from failed image reads
    def collate_fn(batch):
        batch = list(filter(lambda x: x is not None, batch))
        return torch.utils.data.dataloader.default_collate(batch)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # Create the output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Saving generated masks to: {OUTPUT_DIR}")

    # Run inference
    with torch.no_grad():
        for images, filenames, original_shapes in tqdm(loader, desc="Generating Masks"):
            # Send data to device
            images = images.to(DEVICE)

            # Get model predictions
            outputs = model(pixel_values=images).logits

            # --- Post-process the output ---
            # 1. Interpolate logits to match the 512x512 input size
            upsampled_logits = F.interpolate(
                outputs,
                size=(512, 512),
                mode='bilinear',
                align_corners=False
            )

            # 2. Get the predicted class (0, 1, 2, or 3) for each pixel
            # This tensor is on the GPU, shape (B, 512, 512)
            pred_masks_512 = torch.argmax(upsampled_logits, dim=1)

            # --- Save each mask in the batch ---
            for i in range(images.shape[0]):
                filename = filenames[i]

                # Get the original (H, W)
                orig_h = original_shapes[0][i].item()
                orig_w = original_shapes[1][i].item()

                # Get the single predicted mask and move to CPU/Numpy
                pred_mask = pred_masks_512[i].cpu().numpy().astype(np.uint8)

                # Convert the 0,1,2,3 mask to an RGB color mask
                color_mask_512 = convert_to_color_mask(pred_mask, CLASS_COLORS)

                # Resize the color mask back to the original image size
                # We use INTER_NEAREST to avoid creating new colors
                color_mask_original_size = cv2.resize(
                    color_mask_512,
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST
                )

                # Convert from RGB (for PIL/plt) to BGR (for cv2.imwrite)
                bgr_mask_to_save = cv2.cvtColor(color_mask_original_size, cv2.COLOR_RGB2BGR)

                # Create a new filename, e.g., "image1.jpg" -> "image1_mask.png"
                base_name = os.path.splitext(filename)[0]
                save_filename = f"{base_name}_mask.png"
                save_path = os.path.join(OUTPUT_DIR, save_filename)

                # Save the mask
                cv2.imwrite(save_path, bgr_mask_to_save)

    print("\nInference complete. All masks have been saved.")


if __name__ == '__main__':
    run_inference()