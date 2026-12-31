import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from conformal import compute_image_metrics, split_conformal_threshold
from datasets import MVTEC_CATEGORIES
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, hard_mining_cosine_loss, smooth_anomaly_map
from pack_exp import pack_experiment


def compute_val_stats_cached(head: WaveletReconHead, val_f: torch.Tensor, val_w: torch.Tensor) -> tuple[tuple[float, float, float, float], dict]:
    head.eval()
    sems, wavs = [], []
    with torch.no_grad():
        for i in range(0, val_f.shape[0], 32):
            vo = head(val_f[i : i + 32], wav_target=val_w[i : i + 32])
            v_sem = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            sems.append(v_sem)
            wavs.append(vo["wav_err"])
    all_s = torch.cat(sems, dim=0)
    all_w = torch.cat(wavs, dim=0)
    s_mu, s_sd = float(all_s.mean().item()), float(all_s.std().clamp_min(1e-6).item())
    w_mu, w_sd = float(all_w.mean().item()), float(all_w.std().clamp_min(1e-6).item())
    diag = {
        "val_sem_mean": s_mu,
        "val_sem_std": s_sd,
        "val_sem_cv": float(s_sd / max(s_mu, 1e-8)),
        "val_wav_mean": w_mu,
        "val_wav_std": w_sd,
        "val_wav_cv": float(w_sd / max(w_mu, 1e-8)),
    }
    return (s_mu, s_sd, w_mu, w_sd), diag


def infer_cached(head: WaveletReconHead, feats: torch.Tensor, wavs: torch.Tensor | None, val_stats=None) -> tuple[np.ndarray, np.ndarray]:
    head.eval()
    sc_l, m_l = [], []
    with torch.no_grad():
        for i in range(0, feats.shape[0], 32):
            w_in = wavs[i : i + 32] if wavs is not None else None
            o = head(feats[i : i + 32], wav_target=w_in, val_stats=val_stats)
            am = smooth_anomaly_map(o["amap"], target_size=224, sigma=4.0)
            sc_l.append(anomaly_map_to_image_score(am, top_frac=0.01).numpy())
            m_l.append(am.squeeze(1).numpy())
    return np.concatenate(sc_l, axis=0), np.concatenate(m_l, axis=0)


def run_one(cat: str, seed: int, variant: str, use_wavelet: bool, run_dir: Path, force: bool = False) -> dict:
    unit_p = run_dir / "metrics" / f"unit_{variant}_{cat}_seed{seed}.json"
    if not force and unit_p.exists():
        print(f"[RESUME] Skipping {variant}/{cat}/seed{seed}", flush=True)
        return json.loads(unit_p.read_text(encoding="utf-8"))

    cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    tr_d = np.load(cdir / f"{cat}_train_seed{seed}.npz")
    val_d = np.load(cdir / f"{cat}_val_seed{seed}.npz")
    cal_d = np.load(cdir / f"{cat}_cal_seed{seed}.npz")
    te_d = np.load(cdir / f"{cat}_test_seed{seed}.npz")

    tr_f = torch.from_numpy(tr_d["features"].astype(np.float32))
    val_f = torch.from_numpy(val_d["features"].astype(np.float32))
    cal_f = torch.from_numpy(cal_d["features"].astype(np.float32))
    te_f = torch.from_numpy(te_d["features"].astype(np.float32))
    te_y, te_m = te_d["labels"], te_d["masks"]

    if use_wavelet:
        tr_w = torch.from_numpy(np.load(cdir / f"{cat}_train_wav_seed{seed}.npz")["wav_targets"].astype(np.float32))
        val_w = torch.from_numpy(np.load(cdir / f"{cat}_val_wav_seed{seed}.npz")["wav_targets"].astype(np.float32))
        cal_w = torch.from_numpy(np.load(cdir / f"{cat}_cal_wav_seed{seed}.npz")["wav_targets"].astype(np.float32))
        te_w = torch.from_numpy(np.load(cdir / f"{cat}_test_wav_seed{seed}.npz")["wav_targets"].astype(np.float32))
    else:
        tr_w = val_w = cal_w = te_w = None

    torch.manual_seed(seed)
    np.random.seed(seed)
    head = WaveletReconHead(
        sem_dim=384,
        wav_dim=18,
        hidden_dim=192,
        bottleneck_type="linear_attn",
        use_wavelet=use_wavelet,
        wav_fusion_mode="zscore_cosine" if use_wavelet else "mse",
        wav_weight=0.25 if use_wavelet else 0.0,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)

    n_tr = tr_f.shape[0]
    best_v, best_st = 1e9, None
    start_ep = 0
    ep_ckpt_p = run_dir / "checkpoints" / f"ckpt_{variant}_{cat}_seed{seed}.pt"
    if not force and ep_ckpt_p.exists():
        st = torch.load(ep_ckpt_p, map_location="cpu")
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep = int(st["epoch"]) + 1
        best_v = float(st["best_v"])
        best_st = st["best_st"]
        print(f"[RESUME-CKPT] {variant}/{cat}/seed{seed} from ep {start_ep}/100", flush=True)

    t0 = time.perf_counter()
    for ep in range(start_ep, 100):
        head.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 32):
            idx = perm[i : i + 32]
            opt.zero_grad()
            out = head(tr_f[idx], wav_target=tr_w[idx] if tr_w is not None else None)
            loss = hard_mining_cosine_loss(out, top_frac=0.10, wav_loss_w=0.50)
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep >= 80:
            head.eval()
            with torch.no_grad():
                vl = float(hard_mining_cosine_loss(head(val_f, wav_target=val_w), top_frac=0.10, wav_loss_w=0.50).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.cpu().clone() for k, v in head.state_dict().items()}

        if (ep + 1) % 10 == 0 or (ep + 1) == 100:
            tmp_p = ep_ckpt_p.with_suffix(".pt.tmp")
            torch.save({"epoch": ep, "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best_v": best_v, "best_st": best_st}, tmp_p)
            tmp_p.replace(ep_ckpt_p)

    train_s = time.perf_counter() - t0
    head.load_state_dict(best_st)
    head.eval()
    ckpt_p = run_dir / "artifacts" / f"{variant}_{cat}_seed{seed}_head.pt"
    torch.save(best_st, ckpt_p)

    if use_wavelet:
        val_stats, val_diag = compute_val_stats_cached(head, val_f, val_w)

        head.wav_fusion_mode = "zscore_cosine"
        head.wav_weight = 0.25
        cal_sc, _ = infer_cached(head, cal_f, cal_w, val_stats=val_stats)
        te_sc, te_maps = infer_cached(head, te_f, te_w, val_stats=val_stats)
        met = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
        for alpha in [0.01, 0.05, 0.10]:
            tau = split_conformal_threshold(cal_sc, alpha=alpha)
            met[f"sc_alpha_{alpha:.2f}"] = compute_image_metrics(te_y, te_sc, threshold=tau)


        head.wav_fusion_mode = "mse"
        head.wav_weight = 0.35
        te_sc_m, te_maps_m = infer_cached(head, te_f, te_w, val_stats=None)
        met_mse = evaluate_anomaly_predictions(te_y, te_sc_m, te_m, te_maps_m)
        met["mse_fusion_eval"] = met_mse
        met["val_dispersion_diag"] = val_diag
    else:
        cal_sc, _ = infer_cached(head, cal_f, None, val_stats=None)
        te_sc, te_maps = infer_cached(head, te_f, None, val_stats=None)
        met = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
        for alpha in [0.01, 0.05, 0.10]:
            tau = split_conformal_threshold(cal_sc, alpha=alpha)
            met[f"sc_alpha_{alpha:.2f}"] = compute_image_metrics(te_y, te_sc, threshold=tau)

    met["best_val_loss"] = best_v
    met["train_seconds"] = float(train_s)
    unit_p.write_text(json.dumps(met, indent=2), encoding="utf-8")
    ep_ckpt_p.unlink(missing_ok=True)
    print(
        f"[{variant:21s} | {cat:10s} seed={seed}] ({train_s:.1f}s) "
        f"ImgAUC={met['image_auroc']:.4f} PixAP={met['pixel_ap']:.4f} AUPRO={met['aupro_030']:.4f}",
        flush=True,
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="MVTec 15-category 100-epoch CosineAnnealingLR run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--variants", nargs="+", default=["wav", "nowav"], choices=["wav", "nowav"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(args.threads)

    run_dir = EXP_ROOT / "runs" / "exp_16_mvtec15_100ep"
    for sub in ["artifacts", "checkpoints", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"seeds": args.seeds, "epochs": 100, "lr": 1e-3, "sched": "cosine"}, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")

    summary = {}
    vmap = [("wav_linear_attn_100ep", True) if v == "wav" else ("nowav_linear_attn_100ep", False) for v in args.variants]
    for variant, use_w in vmap:
        per_cat = {}
        for cat in MVTEC_CATEGORIES:
            per_cat[cat] = {}
            for s in args.seeds:
                per_cat[cat][f"seed_{s}"] = run_one(cat, s, variant, use_w, run_dir, force=args.force)

        macro = {}
        for k in ["image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "pixel_ap", "aupro_030"]:
            vals = [per_cat[c][f"seed_{s}"][k] for c in MVTEC_CATEGORIES for s in args.seeds]
            macro[k] = {"mean": float(np.mean(vals)), "std_across_cat_seed": float(np.std(vals))}
        summary[variant] = {"per_category": per_cat, "macro_mean": macro}

    (run_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_16_mvtec15_100ep\n- All 15 MVTec AD classes trained 100ep CosineAnnealingLR (Wavelet+LinearAttn vs No-Wavelet Dinomaly-style).\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_16.", encoding="utf-8")
    pack_experiment(run_dir, note="All 15 MVTec AD classes at 100 epochs CosineAnnealingLR")


if __name__ == "__main__":
    main()
