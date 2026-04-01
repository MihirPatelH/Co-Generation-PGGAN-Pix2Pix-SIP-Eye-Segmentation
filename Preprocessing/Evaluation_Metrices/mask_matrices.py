import numpy as np
import cv2
import os
from skimage.metrics import structural_similarity as ssim
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


class PGGANEvaluator:
    def __init__(self, real_masks, synth_masks):
        # Data conversion and normalization
        self.real = real_masks.astype(np.float32)
        self.synth = synth_masks.astype(np.float32)
        # Pre-compute heatmaps for SSIM metrics
        self.avg_real = np.mean(self.real, axis=0)
        self.avg_synth = np.mean(self.synth, axis=0)

    # --- 1. PRECISION & RECALL FOR DISTRIBUTIONS (PRD) ---
    def compute_prd(self, k=5):
        def extract_features(masks):
            features = []
            for m in masks:
                m_uint8 = (m * 255).astype(np.uint8)
                area = np.sum(m)
                contours, _ = cv2.findContours(m_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                perimeter = cv2.arcLength(contours[0], True) if contours else 0
                moments = cv2.moments(m_uint8)
                hu = cv2.HuMoments(moments).flatten()
                features.append([area, perimeter] + hu.tolist())
            return np.array(features)

        f_real = extract_features(self.real)
        f_synth = extract_features(self.synth)
        f_min, f_max = f_real.min(axis=0), f_real.max(axis=0)
        f_real = (f_real - f_min) / (f_max - f_min + 1e-6)
        f_synth = (f_synth - f_min) / (f_max - f_min + 1e-6)

        nn_real = NearestNeighbors(n_neighbors=k).fit(f_real)
        dists, _ = nn_real.kneighbors(f_synth)
        precision = np.mean(dists.min(axis=1) < 0.1)

        nn_synth = NearestNeighbors(n_neighbors=k).fit(f_synth)
        dists, _ = nn_synth.kneighbors(f_real)
        recall = np.mean(dists.min(axis=1) < 0.1)
        return precision, recall

    # --- 2. AVERAGE SYMMETRIC SURFACE DISTANCE (ASSD) ---
    def compute_assd(self, num_samples=100):
        def get_border_coords(mask):
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: return np.array([[0, 0]])
            pts = np.vstack(contours).squeeze()
            if pts.ndim == 1: pts = pts.reshape(-1, 2)
            return pts - np.mean(pts, axis=0)

        assd_list = []
        n = min(len(self.real), len(self.synth), num_samples)
        for i in range(n):
            r_pts = get_border_coords(self.real[i])
            s_pts = get_border_coords(self.synth[i])
            d_rs = cdist(r_pts, s_pts, 'euclidean')
            d_sr = cdist(s_pts, r_pts, 'euclidean')
            assd_list.append((np.mean(np.min(d_rs, axis=1)) + np.mean(np.min(d_sr, axis=1))) / 2)
        return np.mean(assd_list)

    # --- 3. MASKED SSIM (Focus on Object Area) ---
    def compute_masked_ssim(self):
        """Calculates structural similarity between the probability heatmaps."""
        avg_real = np.mean(self.real, axis=0)
        avg_synth = np.mean(self.synth, axis=0)
        # ssim is imported from skimage.metrics
        score = ssim(avg_real, avg_synth, data_range=1.0)
        return score

    # --- 4. MULTI-SCALE SSIM (MS-SSIM) ---
    def compute_ms_ssim(self):
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        msssim = []
        curr_real, curr_synth = self.avg_real, self.avg_synth
        for w in weights:
            score = ssim(curr_real, curr_synth, data_range=1.0)
            msssim.append(score ** w)
            curr_real = cv2.resize(curr_real, (curr_real.shape[1] // 2, curr_real.shape[0] // 2))
            curr_synth = cv2.resize(curr_synth, (curr_synth.shape[1] // 2, curr_synth.shape[0] // 2))
        return np.prod(msssim)

    def run_all(self):
        print("\nCalculating metrics (512x512)...")
        prec, rec = self.compute_prd()
        assd = self.compute_assd()
        m_ssim = self.compute_masked_ssim()
        ms_ssim = self.compute_ms_ssim()

        print(f"\n{'=' * 45}")
        print(f"      PGGAN EVALUATION RESULTS (512x512)")
        print(f"{'=' * 45}")
        print(f"1. Precision (Quality):  {prec:.4f}")
        print(f"2. Recall (Diversity):   {rec:.4f}")
        print(f"3. ASSD (Edge Error):    {assd:.4f} pixels")
        print(f"4. Masked SSIM:          {m_ssim:.4f}")
        print(f"5. MS-SSIM (Multi-Scale): {ms_ssim:.4f}")
        print(f"{'=' * 45}\n")


# --- DATA LOADING ---
def load_masks_from_folder(folder_path, target_size=(512, 512)):
    mask_list = []
    if not os.path.exists(folder_path): return np.array([])
    for f in sorted(os.listdir(folder_path)):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = cv2.imread(os.path.join(folder_path, f), 0)
            if img is not None:
                img = cv2.resize(img, target_size)
                _, b = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
                mask_list.append(b)
    return np.array(mask_list)


if __name__ == "__main__":
    REAL_PATH = "path/to/real_masks"
    SYNTH_PATH = "path/to/synthetic_masks"

    real_data = load_masks_from_folder(REAL_PATH)
    synth_data = load_masks_from_folder(SYNTH_PATH)

    if real_data.size > 0 and synth_data.size > 0:
        evaluator = PGGANEvaluator(real_data, synth_data)
        evaluator.run_all()