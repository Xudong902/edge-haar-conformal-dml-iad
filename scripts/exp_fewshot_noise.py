import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from conformal import compute_image_metrics, split_conformal_threshold
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, hard_mining_cosine_loss, smooth_anomaly_map
from pack_exp import pack_experiment
from wavelet_modules import MultiScaleHaarTarget


def train_head_on_cached(
    tr_feats: torch.Tensor,
    tr_wavs: torch.Tensor,
    val_feats: torch.Tensor,
    val_wavs: torch.Tensor,
    wav_fusion_mode: str,
    wav_weight: float,
    wav_loss_w: float,
    epochs: int = 35,
    seed: int = 42,
) -> tuple[WaveletReconHead, tuple | None]:
    torch.manual_seed(seed)
    head = WaveletReconHead(
        sem_dim=384,
        wav_dim=18,
        hidden_dim=192,
        bottleneck_type="linear_attn",
        use_wavelet=True,
        wav_fusion_mode=wav_fusion_mode,
        wav_weight=wav_weight,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(tr_feats, tr_wavs), batch_size=32, shuffle=True)
    best_v, best_st = 1e9, None
    for _ in range(epochs):
        head.train()
        for fb, wb in dl:
            opt.zero_grad()
            loss = hard_mining_cosine_loss(head(fb, wav_target=wb), wav_loss_w=wav_loss_w)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(hard_mining_cosine_loss(head(val_feats, wav_target=val_wavs), wav_loss_w=wav_loss_w).item())
        if vl < best_v:
            best_v = vl
            best_st = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_st)
    head.eval()

    val_stats = None
    if wav_fusion_mode == "zscore_cosine":
        with torch.no_grad():
            vo = head(val_feats, wav_target=val_wavs)
            v_sem = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            v_wav = vo["wav_err"]
            val_stats = (
                float(v_sem.mean().item()),
                float(v_sem.std().clamp_min(1e-6).item()),
                float(v_wav.mean().item()),
                float(v_wav.std().clamp_min(1e-6).item()),
            )
    return head, val_stats


@torch.no_grad()
def eval_head(head: WaveletReconHead, feats: torch.Tensor, wavs: torch.Tensor, val_stats) -> tuple[np.ndarray, np.ndarray]:
    sc_l, m_l = [], []
    for i in range(0, feats.shape[0], 32):
        out = head(feats[i : i + 32], wav_target=wavs[i : i + 32], val_stats=val_stats)
        amap = smooth_anomaly_map(out["amap"], target_size=224, sigma=4.0)
        sc = anomaly_map_to_image_score(amap, top_frac=0.01)
        sc_l.append(sc.numpy())
        m_l.append(amap.squeeze(1).numpy())
    return np.concatenate(sc_l, axis=0), np.concatenate(m_l, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot & Gaussian noise stress experiments")
    parser.add_argument("--auto-pack", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(4)

    run_dir = EXP_ROOT / "runs" / "exp_11_fewshot_noise"
    for sub in ["artifacts", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"experiment_name": run_dir.name}, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )

    results = {"few_shot": {}, "noise_stress": {}}


    fewshot_targets = [
        ("kolektorsdd2", "kolektorsdd2", "mse", 0.35, 0.50, 25),
        ("mvtec_ad", "bottle", "zscore_cosine", 0.25, 0.15, 35),
        ("mvtec_ad", "metal_nut", "zscore_cosine", 0.25, 0.15, 35),
        ("mvtec_ad", "cable", "zscore_cosine", 0.25, 0.15, 35),
        ("mvtec_ad", "pill", "zscore_cosine", 0.25, 0.15, 35),
    ]
    for ds_name, cat, fmode, ww, wlw, ep in fewshot_targets:
        cdir = EXP_ROOT / "feature_cache" / ds_name
        tr_f = torch.from_numpy(np.load(cdir / f"{cat}_train_seed42.npz")["features"].astype(np.float32))
        tr_w = torch.from_numpy(np.load(cdir / f"{cat}_train_wav_seed42.npz")["wav_targets"].astype(np.float32))
        val_f = torch.from_numpy(np.load(cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
        val_w = torch.from_numpy(np.load(cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
        cal_f = torch.from_numpy(np.load(cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32))
        cal_w = torch.from_numpy(np.load(cdir / f"{cat}_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
        te_npz = np.load(cdir / f"{cat}_test_seed42.npz")
        te_f = torch.from_numpy(te_npz["features"].astype(np.float32))
        te_w = torch.from_numpy(np.load(cdir / f"{cat}_test_wav_seed42.npz")["wav_targets"].astype(np.float32))
        te_y, te_m = te_npz["labels"], te_npz["masks"]

        results["few_shot"][cat] = {}
        for frac in [0.25, 0.50, 1.00]:
            n_sub = max(4, int(round(tr_f.shape[0] * frac)))
            head, vstats = train_head_on_cached(tr_f[:n_sub], tr_w[:n_sub], val_f, val_w, fmode, ww, wlw, epochs=ep, seed=42)
            cal_sc, _ = eval_head(head, cal_f, cal_w, vstats)
            te_sc, te_maps = eval_head(head, te_f, te_w, vstats)
            met = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
            tau05 = split_conformal_threshold(cal_sc, alpha=0.05)
            met.update(compute_image_metrics(te_y, te_sc, threshold=tau05))
            met["n_train_used"] = n_sub
            results["few_shot"][cat][f"frac_{frac:.2f}"] = met
            print(f"[FEWSHOT] {cat:12s} frac={frac:.2f} (n={n_sub}) -> ImgAUC={met['image_auroc']:.4f} PixAP={met['pixel_ap']:.4f} FPR@0.05={met['empirical_fpr']:.4f}", flush=True)


    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True)
    haar = MultiScaleHaarTarget()
    for cat in ["bottle", "metal_nut"]:
        sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42)
        ckpt = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / f"{cat}_seed42_head.pt"
        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25)
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        head.eval()

        cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
        val_f = torch.from_numpy(np.load(cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
        val_w = torch.from_numpy(np.load(cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
        cal_f = torch.from_numpy(np.load(cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32))
        cal_w = torch.from_numpy(np.load(cdir / f"{cat}_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
        with torch.no_grad():
            vo = head(val_f, wav_target=val_w)
            vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            vstats = (float(vs.mean()), float(vs.std().clamp_min(1e-6)), float(vo["wav_err"].mean()), float(vo["wav_err"].std().clamp_min(1e-6)))
        cal_sc, _ = eval_head(head, cal_f, cal_w, vstats)
        tau05 = split_conformal_threshold(cal_sc, alpha=0.05)

        ds_te = InspectionDataset(sp["test"], img_size=224)
        imgs_clean = torch.stack([ds_te[i]["image"] for i in range(len(ds_te))], dim=0)
        te_y = np.array([ds_te[i]["label"] for i in range(len(ds_te))], dtype=np.int64)
        te_m = np.stack([ds_te[i]["mask"].numpy() for i in range(len(ds_te))], axis=0)

        results["noise_stress"][cat] = {}
        for sigma_n in [0.00, 0.05, 0.10]:
            torch.manual_seed(42)
            imgs_n = imgs_clean + sigma_n * torch.randn_like(imgs_clean) if sigma_n > 0 else imgs_clean
            with torch.no_grad():
                f_l, w_l = [], []
                for i in range(0, imgs_n.shape[0], 32):
                    b = imgs_n[i : i + 32]
                    f_l.append(extractor(b))
                    w_l.append(haar(b))
                te_sc, te_maps = eval_head(head, torch.cat(f_l, dim=0), torch.cat(w_l, dim=0), vstats)
            met = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
            met.update(compute_image_metrics(te_y, te_sc, threshold=tau05))
            results["noise_stress"][cat][f"noise_{sigma_n:.2f}"] = met
            print(f"[NOISE] {cat:10s} sigma={sigma_n:.2f} -> ImgAUC={met['image_auroc']:.4f} PixAP={met['pixel_ap']:.4f} FPR@0.05(clean_cal)={met['empirical_fpr']:.4f}", flush=True)

    (run_dir / "metrics" / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_11_fewshot_noise\n- Few-shot (25%/50%/100%) and Gaussian sensor noise stress evaluation.\n", encoding="utf-8")
    (run_dir / "logs" / "train_stdout.log").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.auto_pack:
        pack_experiment(run_dir, note="Few-shot nominal and Gaussian noise robustness experiments")


if __name__ == "__main__":
    main()
