import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

# -------- Dataset --------
class EyeSegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir)])
        self.mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx])
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        label_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
        label_mask[np.all(mask == [0, 0, 0], axis=-1)] = 0  # background
        label_mask[np.all(mask == [255, 0, 0], axis=-1)] = 1  # sclera
        label_mask[np.all(mask == [0, 255, 0], axis=-1)] = 2  # iris
        label_mask[np.all(mask == [0, 0, 255], axis=-1)] = 3  # pupil

        if self.transform:
            augmented = self.transform(image=image, mask=label_mask)
            image = augmented["image"]
            label_mask = augmented["mask"]

        return image, label_mask.long()

# -------- Transforms --------
def get_transforms():
    return A.Compose([
        A.Resize(512, 512),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2()
    ])

# -------- Metrics --------
def compute_all_metrics(preds, masks, num_classes=4):
    preds = preds.view(-1)
    masks = masks.view(-1)
    dice_scores, iou_scores, precision_scores, recall_scores = [], [], [], []

    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        pred_sum = pred_inds.sum().item()
        target_sum = target_inds.sum().item()

        dice = (2. * intersection) / (pred_sum + target_sum + 1e-8)
        iou = intersection / (union + 1e-8)
        precision = intersection / (pred_sum + 1e-8)
        recall = intersection / (target_sum + 1e-8)

        dice_scores.append(dice)
        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)

    return dice_scores, iou_scores, precision_scores, recall_scores

# -------- Training --------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_masks = [], []

    for images, masks in tqdm(loader, desc="Training"):
        images, masks = images.to(device), masks.to(device)
        outputs = model(pixel_values=images).logits
        outputs = F.interpolate(outputs, size=masks.shape[-2:], mode='bilinear', align_corners=False)

        loss = criterion(outputs, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.append(torch.argmax(outputs, dim=1).cpu())
        all_masks.append(masks.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    dice, iou, prec, rec = compute_all_metrics(all_preds, all_masks)
    return total_loss / len(loader), dice, iou, prec, rec

# -------- Validation --------
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_masks = []

    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validation"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(pixel_values=images).logits
            outputs = F.interpolate(outputs, size=masks.shape[-2:], mode='bilinear', align_corners=False)
            loss = criterion(outputs, masks)
            total_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_masks.append(masks.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_masks = torch.cat(all_masks, dim=0)
    dice, iou, prec, rec = compute_all_metrics(all_preds, all_masks)
    return total_loss / len(loader), dice, iou, prec, rec


# -------- Main --------
if __name__ == '__main__':
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = ["background", "sclera", "iris", "pupil"]

    train_dataset = EyeSegmentationDataset(
        image_dir="DATASETS/SBVPI_training_dataset_with_700/training/images",
        mask_dir="DATASETS/SBVPI_training_dataset_with_700/training/masks",
        transform=get_transforms()
    )
    val_dataset = EyeSegmentationDataset(
        image_dir="DATASETS/SBVPI_training_dataset_with_700/validation/images",
        mask_dir="DATASETS/SBVPI_training_dataset_with_700/validation/masks",
        transform=get_transforms()
    )

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=4,
        ignore_mismatched_sizes=True
    )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = nn.CrossEntropyLoss()

    epochs = 15

    # --- New variables for model saving ---
    best_avg_score = 0.0
    save_path_best = "segformer-b2-eye-segmentation_SBVPI_1500_with_700_best_model"
    save_path_last = "segformer-b2-eye-segmentation_SBVPI_1500_with_700_last_model"
    # --- End new variables ---

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        train_loss, tr_dice, tr_iou, tr_prec, tr_rec = train_one_epoch(model, train_loader, optimizer, criterion,
                                                                       device)
        val_loss, val_dice, val_iou, val_prec, val_rec = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"[{', '.join(class_names)}]")

        print(f"Train  → F1 (Dice): {[round(d, 4) for d in tr_dice]} | IoU: {[round(i, 4) for i in tr_iou]}")
        print(f"        Precision : {[round(p, 4) for p in tr_prec]} | Recall: {[round(r, 4) for r in tr_rec]}")

        print(f"Val    → F1 (Dice): {[round(d, 4) for d in val_dice]} | IoU: {[round(i, 4) for i in val_iou]}")
        print(f"        Precision : {[round(p, 4) for p in val_prec]} | Recall: {[round(r, 4) for r in val_rec]}")

        # --- New logic for saving best model ---
        # Calculate the average of the mean of all validation scores
        m_dice = np.mean(val_dice)
        m_iou = np.mean(val_iou)
        m_prec = np.mean(val_prec)
        m_rec = np.mean(val_rec)
        current_avg_score = (m_dice + m_iou + m_prec + m_rec) / 4.0

        print(f"Current Avg Val Score: {current_avg_score:.4f} | Best Avg Val Score: {best_avg_score:.4f}")

        if current_avg_score > best_avg_score:
            best_avg_score = current_avg_score
            print(f"New best model found! Saving to {save_path_best}")
            model.save_pretrained(save_path_best)
        # --- End new logic ---

    # --- Save the last model after all epochs are done ---
    print(f"\nTraining finished. Saving last model to {save_path_last}")
    model.save_pretrained(save_path_last)