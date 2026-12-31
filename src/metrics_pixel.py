import numpy as np
from skimage.measure import label as cc_label
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


def compute_f1_max(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    denom = precision + recall
    f1 = np.where(denom > 0, 2.0 * precision * recall / denom, 0.0)
    return float(np.max(f1))


def compute_aupro(masks: np.ndarray, amaps: np.ndarray, max_fpr: float = 0.30, num_thresholds: int = 100) -> float:
    masks_bin = (masks > 0).astype(np.uint8)
    if np.sum(masks_bin) == 0:
        return float("nan")

    normal_pixels = masks_bin == 0

    regions = []
    for i in range(masks_bin.shape[0]):
        if np.any(masks_bin[i]):
            lbl = cc_label(masks_bin[i], connectivity=2)
            for r_id in range(1, lbl.max() + 1):
                regions.append((i, lbl == r_id))

    if not regions:
        return float("nan")

    lo = float(np.min(amaps))
    hi = float(np.max(amaps))
    if hi <= lo:
        return 0.0

    thresholds = np.linspace(hi, lo, num_thresholds)
    fprs, pros = [0.0], [0.0]
    n_normal = float(np.sum(normal_pixels))

    for thr in thresholds:
        pred = amaps >= thr
        fpr = float(np.sum(pred & normal_pixels)) / max(1.0, n_normal)
        if fpr > max_fpr:
            break
        overlaps = [float(np.sum(pred[i] & r_mask)) / float(np.sum(r_mask)) for i, r_mask in regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    if fprs[-1] < max_fpr:
        fprs.append(max_fpr)
        pros.append(pros[-1])

    order = np.argsort(fprs)
    fprs_arr = np.asarray(fprs)[order] / max_fpr
    pros_arr = np.asarray(pros)[order]
    return float(auc(fprs_arr, pros_arr))


def evaluate_anomaly_predictions(
    img_labels: np.ndarray,
    img_scores: np.ndarray,
    gt_masks: np.ndarray,
    pixel_maps: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(img_labels, dtype=np.int64)
    s = np.asarray(img_scores, dtype=np.float64)
    m = (np.asarray(gt_masks) > 0).astype(np.uint8).ravel()
    p = np.asarray(pixel_maps, dtype=np.float64).ravel()

    out = {
        "image_auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "image_ap": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "image_f1_max": compute_f1_max(y, s) if len(np.unique(y)) > 1 else float("nan"),
        "pixel_auroc": float(roc_auc_score(m, p)) if len(np.unique(m)) > 1 else float("nan"),
        "pixel_ap": float(average_precision_score(m, p)) if len(np.unique(m)) > 1 else float("nan"),
        "aupro_030": compute_aupro(gt_masks, pixel_maps, max_fpr=0.30, num_thresholds=80),
    }
    return out
