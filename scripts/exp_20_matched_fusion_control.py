import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
from datasets import load_kolektorsdd2
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map

OUT_DIR = EXP_ROOT / "runs" / "exp_20_review_controls" / "metrics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_masks(records, hw=(224, 224)):
    from PIL import Image
    masks = []
    for r in records:
        if r.mask_path is not None and r.mask_path.exists():
            m = Image.open(r.mask_path).convert("L").resize((hw[1], hw[0]), Image.NEAREST)
            masks.append((np.asarray(m, dtype=np.uint8) > 0).astype(np.uint8))
        else:
            masks.append(np.zeros(hw, dtype=np.uint8))
    return np.stack(masks, axis=0)


@torch.no_grad()
def eval_head_errors(head, sem_np, wav_np, bs=64):
    sem_e, wm_e, wc_e = [], [], []
    n = sem_np.shape[0]
    for i in range(0, n, bs):
        s = torch.from_numpy(sem_np[i:i+bs].astype(np.float32))
        w = torch.from_numpy(wav_np[i:i+bs].astype(np.float32))
        out = head(s, wav_target=w)

        es = F.interpolate(out["sem_err"], size=w.shape[-2:], mode="bilinear", align_corners=False)
        ew_mse = ((out["pred_wav"] - w) ** 2).mean(dim=1, keepdim=True)
        pn = F.normalize(out["pred_wav"], dim=1, eps=1e-12)
        wn = F.normalize(w, dim=1, eps=1e-12)
        ew_cos = 1.0 - (pn * wn).sum(dim=1, keepdim=True)
        sem_e.append(es.numpy()); wm_e.append(ew_mse.numpy()); wc_e.append(ew_cos.numpy())
    return np.concatenate(sem_e, 0), np.concatenate(wm_e, 0), np.concatenate(wc_e, 0)


def score_and_eval(amap_np, labels, masks):
    up = smooth_anomaly_map(torch.from_numpy(amap_np), target_size=(224, 224), sigma=4.0)
    sc = anomaly_map_to_image_score(up, top_frac=0.01).numpy()
    m = evaluate_anomaly_predictions(labels, sc, masks, up.squeeze(1).numpy())
    return {k: float(m[k]) for k in ["image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "pixel_ap", "aupro_030"]}


def main():
    print("=== 1. Matched Fusion Control on EXACT exp_03 Checkpoints (25ep, bs=16, wav_loss_w=0.50) ===", flush=True)
    modes = ["mse_w035", "zscore_mse_w035", "zscore_cos_w025", "zscore_cos_w035", "sem_only"]
    res = {m: {} for m in modes}
    fc = EXP_ROOT / "feature_cache" / "kolektorsdd2"

    for seed in [42, 100, 2026]:
        sp = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=seed, strict_count_check=True)
        test_recs = sp["test"]
        labels = np.array([r.label for r in test_recs], dtype=np.int64)
        masks = load_masks(test_recs, hw=(224, 224))

        val_sem = np.load(fc / f"kolektorsdd2_val_seed{seed}.npz")["features"]
        val_wav = np.load(fc / f"kolektorsdd2_val_wav_seed{seed}.npz")["wav_targets"]
        te_sem = np.load(fc / f"kolektorsdd2_test_seed{seed}.npz")["features"]
        te_wav = np.load(fc / f"kolektorsdd2_test_wav_seed{seed}.npz")["wav_targets"]

        head = WaveletReconHead(sem_dim=384, hidden_dim=192, wav_dim=18, num_blocks=2, drop_prob=0.4,
                                bottleneck_type="linear_attn", use_wavelet=True)
        ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / f"kolektorsdd2_seed{seed}_head.pt"
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        head.eval()

        vs, vwm, vwc = eval_head_errors(head, val_sem, val_wav)
        ts, twm, twc = eval_head_errors(head, te_sem, te_wav)
        mu_s, sd_s = float(vs.mean()), float(vs.std() + 1e-8)
        mu_wm, sd_wm = float(vwm.mean()), float(vwm.std() + 1e-8)
        mu_wc, sd_wc = float(vwc.mean()), float(vwc.std() + 1e-8)

        amaps = {
            "mse_w035": ts + 0.35 * twm,
            "zscore_mse_w035": (ts - mu_s) / sd_s + 0.35 * (twm - mu_wm) / sd_wm,
            "zscore_cos_w025": (ts - mu_s) / sd_s + 0.25 * (twc - mu_wc) / sd_wc,
            "zscore_cos_w035": (ts - mu_s) / sd_s + 0.35 * (twc - mu_wc) / sd_wc,
            "sem_only": ts,
        }
        for mk, am in amaps.items():
            m = score_and_eval(am, labels, masks)
            res[mk][f"seed_{seed}"] = m
            print(f"  seed={seed} {mk:16s}: ImgAUC={m['image_auroc']:.4f} ImgAP={m['image_ap']:.4f} F1={m['image_f1_max']:.4f} PixAP={m['pixel_ap']:.4f} AUPRO={m['aupro_030']:.4f}", flush=True)

    print("\n=== SUMMARY (3-seed mean +/- std) ===", flush=True)
    summary = {}
    for mk in modes:
        s = {}
        for k in ["image_auroc", "image_ap", "image_f1_max", "pixel_ap", "aupro_030"]:
            vs = [res[mk][f"seed_{sd}"][k] for sd in [42, 100, 2026]]
            s[k] = {"mean": float(np.mean(vs)), "std": float(np.std(vs))}
        summary[mk] = {"per_seed": res[mk], "agg": s}
        print(f"  {mk:16s}: " + " | ".join(f"{k[:6]}={s[k]['mean']:.4f}+/-{s[k]['std']:.4f}" for k in ["image_auroc","image_ap","image_f1_max","pixel_ap","aupro_030"]), flush=True)


    print("\n=== 2. np.quantile(..., method='higher') Verification ===")
    for n, a in [(42, 0.05), (78, 0.05), (150, 0.05), (299, 0.01), (417, 0.01)]:
        arr = np.arange(1, n + 1, dtype=np.float64)
        k = min(n, math.ceil((n + 1) * (1.0 - a) - 1e-12))
        q_exact = float(arr[k - 1])
        q_bug = float(np.quantile(arr, min(1.0, k / n), method="higher"))
        print(f"  n={n:3d} a={a:.2f}: k_exact={k:3d} -> exact S_(k)={q_exact:.0f} | np.quantile(k/n, 'higher')={q_bug:.0f} (shift=+{q_bug-q_exact:.0f})")

    out_p = OUT_DIR / "matched_fusion_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
