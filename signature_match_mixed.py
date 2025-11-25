import os
import cv2
import numpy as np
import pandas as pd

from itertools import combinations
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

IMAGES_DIR = "mixed"                     
OUTPUT_XLSX = "results_mixed.xlsx"        
IMG_SIZE = (420, 200)                     
CLAHE_CLIP = 2.5                          
RANDOM_SEED = 42                          
np.random.seed(RANDOM_SEED)


def load_gray(path: str) -> np.ndarray:
    """Load image as grayscale. Raise clear error if missing."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def crop_to_ink(img: np.ndarray, pad: int = 8) -> np.ndarray:
   
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(th)

    if coords is None:
        return img

    x, y, w, h = cv2.boundingRect(coords)

    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img.shape[1], x + w + pad)
    y1 = min(img.shape[0], y + h + pad)

    return img[y0:y1, x0:x1]


def resize_pad(img: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:

    h, w = img.shape
    tw, th = target_size

    scale = min(tw / w, th / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_w = tw - new_w
    pad_h = th - new_h

    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=255,     
    )
    return padded


def preprocess_image(path: str) -> np.ndarray:
    img = load_gray(path)

    img = crop_to_ink(img, pad=8)
    img = resize_pad(img, IMG_SIZE)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    img = clahe.apply(img)

    img = cv2.GaussianBlur(img, (3, 3), 0)

    th = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        7,
    )
    kernel = np.ones((2, 2), np.uint8)
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    return cleaned

def safe_ssim(a_img: np.ndarray, b_img: np.ndarray) -> float:

    a = a_img.astype(np.float32) / 255.0
    b = b_img.astype(np.float32) / 255.0

    try:
        score = ssim(a, b, data_range=1.0)
    except Exception:
        score = 1.0 - np.mean(np.abs(a - b))

    score = float(score)
    return float(np.clip(score, 0.0, 1.0))


def orb_score(img1: np.ndarray, img2: np.ndarray) -> float:
   
    orb = cv2.ORB_create(600)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        matches = bf.knnMatch(des1, des2, k=2)
    except Exception:
        return 0.0

    good = []
    for m_n in matches:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    denom = max(1, min(len(kp1), len(kp2)))
    score = len(good) / denom
    return float(np.clip(score, 0.0, 1.0))

def signer_id(filename: str) -> str:
    name = os.path.splitext(filename)[0]
    return name.split("_")[0]


def evaluate_for_cutoff(scores: np.ndarray, y_true: np.ndarray, cutoff: float) -> dict:
    preds = (scores >= cutoff).astype(int)

    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    return {
        "cutoff": float(cutoff),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fp": fp,
        "fn": fn,
    }


def find_best_weight_and_cutoff(
    ssim_scores: np.ndarray,
    orb_scores: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float, dict]:
    best_w = 0.5
    best_cutoff = 0.5
    best_metrics = None

    perfect_found = False
    best_perfect_score = None

    best_non_perfect_score = None

    for w in np.linspace(0.0, 1.0, 11):  
        combined = w * ssim_scores + (1.0 - w) * orb_scores
        unique_scores = np.unique(combined)

        for t in unique_scores:
            metrics = evaluate_for_cutoff(combined, y_true, t)
            fp = metrics["fp"]
            fn = metrics["fn"]
            f1 = metrics["f1"]

          
            if fp == 0 and fn == 0:
                score_tuple = (-f1,)  
                if (not perfect_found) or (score_tuple < best_perfect_score):
                    perfect_found = True
                    best_perfect_score = score_tuple
                    best_w = float(w)
                    best_cutoff = float(t)
                    best_metrics = metrics
                continue

            if not perfect_found:
                score_tuple = (fp + fn, -f1)
                if (best_non_perfect_score is None) or (score_tuple < best_non_perfect_score):
                    best_non_perfect_score = score_tuple
                    best_w = float(w)
                    best_cutoff = float(t)
                    best_metrics = metrics

    return best_w, best_cutoff, best_metrics


def main():
    files = sorted(
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    if not files:
        raise SystemExit(f"No images found in folder: {IMAGES_DIR}")

    print(f"Found {len(files)} images in '{IMAGES_DIR}'")

    preprocessed = {}
    for fname in files:
        path = os.path.join(IMAGES_DIR, fname)
        preprocessed[fname] = preprocess_image(path)

    rows = []
    ssim_list = []
    orb_list = []
    y_true_list = []

    for f1, f2 in combinations(files, 2):
        img1 = preprocessed[f1]
        img2 = preprocessed[f2]

        ssim_score_val = safe_ssim(img1, img2)
        orb_score_val = orb_score(img1, img2)

        gt = 1 if signer_id(f1) == signer_id(f2) else 0

        rows.append({
            "img1": f1,
            "img2": f2,
            "ssim": ssim_score_val,
            "orb": orb_score_val,
            "ground_truth": gt,
        })

        ssim_list.append(ssim_score_val)
        orb_list.append(orb_score_val)
        y_true_list.append(gt)

    df = pd.DataFrame(rows)

    ssim_arr = np.array(ssim_list, dtype=float)
    orb_arr = np.array(orb_list, dtype=float)
    y_true = np.array(y_true_list, dtype=int)

    w_best, cutoff_best, metrics = find_best_weight_and_cutoff(
        ssim_arr,
        orb_arr,
        y_true,
    )

    print(f"Chosen weight for SSIM: {w_best:.2f} (ORB weight = {1.0 - w_best:.2f})")
    print(f"Chosen cutoff: {cutoff_best:.4f}")
    print(
        f"Accuracy={metrics['accuracy']:.4f}, "
        f"Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"FP={metrics['fp']}, FN={metrics['fn']}"
    )

    df["combined_score"] = w_best * df["ssim"] + (1.0 - w_best) * df["orb"]
    df["predicted"] = (df["combined_score"] >= cutoff_best).astype(int)

    scores_df = df[[
        "img1",
        "img2",
        "ssim",
        "orb",
        "combined_score",
        "ground_truth",
        "predicted",
    ]].copy()
    scores_df = scores_df.rename(columns={"combined_score": "match_score"})



    metrics_df = pd.DataFrame([{
        "ssim_weight": w_best,
        "orb_weight": 1.0 - w_best,
        "cutoff_score": cutoff_best,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "false_positives": metrics["fp"],
        "false_negatives": metrics["fn"],
    }])

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        scores_df.to_excel(writer, sheet_name="scores", index=False)
        metrics_df.to_excel(writer, sheet_name="metrics", index=False)

    print(f"Results saved to: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
import os
import cv2
import numpy as np
import pandas as pd

from itertools import combinations
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

IMAGES_DIR = "mixed"                      
OUTPUT_XLSX = "results_mixed.xlsx"        
IMG_SIZE = (420, 200)                     
CLAHE_CLIP = 2.5                         
RANDOM_SEED = 42                          
np.random.seed(RANDOM_SEED)



def load_gray(path: str) -> np.ndarray:
    """Load image as grayscale. Raise clear error if missing."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def crop_to_ink(img: np.ndarray, pad: int = 8) -> np.ndarray:

    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(th)

    if coords is None:
        return img

    x, y, w, h = cv2.boundingRect(coords)

    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img.shape[1], x + w + pad)
    y1 = min(img.shape[0], y + h + pad)

    return img[y0:y1, x0:x1]


def resize_pad(img: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    
    h, w = img.shape
    tw, th = target_size

    scale = min(tw / w, th / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pad_w = tw - new_w
    pad_h = th - new_h

    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=255,     
    )
    return padded


def preprocess_image(path: str) -> np.ndarray:
    
    img = load_gray(path)

    img = crop_to_ink(img, pad=8)
    img = resize_pad(img, IMG_SIZE)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    img = clahe.apply(img)

    img = cv2.GaussianBlur(img, (3, 3), 0)

    th = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        7,
    )

    kernel = np.ones((2, 2), np.uint8)
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    return cleaned



def safe_ssim(a_img: np.ndarray, b_img: np.ndarray) -> float:
    
    a = a_img.astype(np.float32) / 255.0
    b = b_img.astype(np.float32) / 255.0

    try:
        score = ssim(a, b, data_range=1.0)
    except Exception:
        score = 1.0 - np.mean(np.abs(a - b))

    score = float(score)

    return float(np.clip(score, 0.0, 1.0))


def orb_score(img1: np.ndarray, img2: np.ndarray) -> float:
    
    orb = cv2.ORB_create(600)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        matches = bf.knnMatch(des1, des2, k=2)
    except Exception:
        return 0.0

    good = []
    for m_n in matches:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good.append(m)

    denom = max(1, min(len(kp1), len(kp2)))
    score = len(good) / denom
    return float(np.clip(score, 0.0, 1.0))


def signer_id(filename: str) -> str:

    name = os.path.splitext(filename)[0]
    return name.split("_")[0]


def evaluate_for_cutoff(scores: np.ndarray, y_true: np.ndarray, cutoff: float) -> dict:
    preds = (scores >= cutoff).astype(int)

    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    return {
        "cutoff": float(cutoff),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fp": fp,
        "fn": fn,
    }


def find_best_weight_and_cutoff(
    ssim_scores: np.ndarray,
    orb_scores: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float, dict]:
    
    best_w = 0.5
    best_cutoff = 0.5
    best_metrics = None

    perfect_found = False
    best_perfect_score = None  

    best_non_perfect_score = None

    for w in np.linspace(0.0, 1.0, 11): 
        combined = w * ssim_scores + (1.0 - w) * orb_scores
        unique_scores = np.unique(combined)

        for t in unique_scores:
            metrics = evaluate_for_cutoff(combined, y_true, t)
            fp = metrics["fp"]
            fn = metrics["fn"]
            f1 = metrics["f1"]

            if fp == 0 and fn == 0:
                score_tuple = (-f1,)  
                if (not perfect_found) or (score_tuple < best_perfect_score):
                    perfect_found = True
                    best_perfect_score = score_tuple
                    best_w = float(w)
                    best_cutoff = float(t)
                    best_metrics = metrics
                continue

            if not perfect_found:
                score_tuple = (fp + fn, -f1)
                if (best_non_perfect_score is None) or (score_tuple < best_non_perfect_score):
                    best_non_perfect_score = score_tuple
                    best_w = float(w)
                    best_cutoff = float(t)
                    best_metrics = metrics

    return best_w, best_cutoff, best_metrics



def main():
    files = sorted(
        f for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    if not files:
        raise SystemExit(f"No images found in folder: {IMAGES_DIR}")

    print(f"Found {len(files)} images in '{IMAGES_DIR}'")

    preprocessed = {}
    for fname in files:
        path = os.path.join(IMAGES_DIR, fname)
        preprocessed[fname] = preprocess_image(path)

    rows = []
    ssim_list = []
    orb_list = []
    y_true_list = []

    for f1, f2 in combinations(files, 2):
        img1 = preprocessed[f1]
        img2 = preprocessed[f2]

        ssim_score_val = safe_ssim(img1, img2)
        orb_score_val = orb_score(img1, img2)

        gt = 1 if signer_id(f1) == signer_id(f2) else 0

        rows.append({
            "img1": f1,
            "img2": f2,
            "ssim": ssim_score_val,
            "orb": orb_score_val,
            "ground_truth": gt,
        })

        ssim_list.append(ssim_score_val)
        orb_list.append(orb_score_val)
        y_true_list.append(gt)

    df = pd.DataFrame(rows)

    ssim_arr = np.array(ssim_list, dtype=float)
    orb_arr = np.array(orb_list, dtype=float)
    y_true = np.array(y_true_list, dtype=int)

    w_best, cutoff_best, metrics = find_best_weight_and_cutoff(
        ssim_arr,
        orb_arr,
        y_true,
    )

    print(f"Chosen weight for SSIM: {w_best:.2f} (ORB weight = {1.0 - w_best:.2f})")
    print(f"Chosen cutoff: {cutoff_best:.4f}")
    print(
        f"Accuracy={metrics['accuracy']:.4f}, "
        f"Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"FP={metrics['fp']}, FN={metrics['fn']}"
    )

    df["combined_score"] = w_best * df["ssim"] + (1.0 - w_best) * df["orb"]
    df["predicted"] = (df["combined_score"] >= cutoff_best).astype(int)

   
    scores_df = df[[
        "img1",
        "img2",
        "ssim",
        "orb",
        "combined_score",
        "ground_truth",
        "predicted",
    ]].copy()

    metrics_df = pd.DataFrame([{
        "ssim_weight": w_best,
        "orb_weight": 1.0 - w_best,
        "cutoff_score": cutoff_best,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "false_positives": metrics["fp"],
        "false_negatives": metrics["fn"],
    }])

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        scores_df.to_excel(writer, sheet_name="scores", index=False)
        metrics_df.to_excel(writer, sheet_name="metrics", index=False)

    print(f"Results saved to: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()