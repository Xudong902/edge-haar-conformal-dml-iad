import math
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def split_conformal_threshold(cal_scores: np.ndarray, alpha: float, tol: float = 1e-12) -> float:
    scores = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = scores.size
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    k_raw = math.ceil((n + 1) * (1.0 - alpha) - tol)
    k = min(n, max(1, k_raw))
    return float(scores[k - 1])


def split_conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    cal = np.asarray(cal_scores, dtype=np.float64)
    test = np.asarray(test_scores, dtype=np.float64)
    n = cal.size

    counts = np.sum(cal[None, :] >= test[:, None], axis=1)
    return (1.0 + counts) / (n + 1.0)


def tolerance_bound_min_n(alpha: float, confidence: float = 0.95) -> int:
    return int(math.ceil(math.log(1.0 - confidence) / math.log(1.0 - alpha)))


def deng_tolerance_threshold(
    cal_scores: np.ndarray,
    alpha: float,
    confidence: float = 0.95,
) -> tuple[float | None, int, bool]:
    scores = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = scores.size
    min_n = tolerance_bound_min_n(alpha, confidence)
    if n < min_n:
        return None, min_n, False


    delta = 1.0 - confidence
    best_r = 1
    cum_prob = 0.0
    for r in range(1, n + 1):
        j = r - 1
        cum_prob += math.comb(n, j) * (alpha ** j) * ((1.0 - alpha) ** (n - j))
        if cum_prob <= delta:
            best_r = r
        else:
            break
    return float(scores[n - best_r]), min_n, True


def compute_image_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    out = {
        "image_auroc": float(roc_auc_score(y, s)),
        "image_ap": float(average_precision_score(y, s)),
    }
    if threshold is not None:
        normal_mask = y == 0
        defect_mask = y == 1
        out["empirical_fpr"] = float(np.mean(s[normal_mask] > threshold)) if np.any(normal_mask) else float("nan")
        out["empirical_tpr"] = float(np.mean(s[defect_mask] > threshold)) if np.any(defect_mask) else float("nan")
    return out
