import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from conformal import compute_image_metrics, deng_tolerance_threshold, split_conformal_pvalues, split_conformal_threshold
from datasets import load_kolektorsdd2
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, hard_mining_cosine_loss, smooth_anomaly_map
from pack_exp import pack_experiment
from wavelet_modules import MultiScaleHaarTarget


class MultiScaleGradTarget(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:

        ll1 = F.avg_pool2d(img, kernel_size=2, stride=2)
        ll2 = F.avg_pool2d(ll1, kernel_size=2, stride=2)

        def grad_3x3(t: torch.Tensor) -> torch.Tensor:
            dx = torch.zeros_like(t)
            dy = torch.zeros_like(t)
            ddiag = torch.zeros_like(t)
            dx[:, :, :, :-1] = t[:, :, :, 1:] - t[:, :, :, :-1]
            dy[:, :, :-1, :] = t[:, :, 1:, :] - t[:, :, :-1, :]
            ddiag[:, :, :-1, :-1] = t[:, :, 1:, 1:] - t[:, :, :-1, :-1]
            return torch.cat([dx, dy, ddiag], dim=1)

        g1_pool = F.avg_pool2d(torch.abs(grad_3x3(ll1)), kernel_size=2, stride=2)
        g2 = grad_3x3(ll2)
        return torch.cat([g1_pool, g2], dim=1)


class AspectDataset(Dataset):

    def __init__(self, records: list, size_hw: tuple[int, int]) -> None:
        self.records = records
        self.size_hw = size_hw
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        h, w = self.size_hw
        img = Image.open(rec.image_path).convert("RGB").resize((w, h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t_img = (torch.from_numpy(arr).permute(2, 0, 1) - self.mean) / self.std

        if rec.mask_path is not None and rec.mask_path.exists():
            m = Image.open(rec.mask_path).convert("L").resize((w, h), Image.NEAREST)
            t_mask = (torch.from_numpy(np.asarray(m, dtype=np.uint8)) > 0).to(torch.uint8)
        else:
            t_mask = torch.zeros((h, w), dtype=torch.uint8)
        return {"image": t_img, "mask": t_mask, "label": int(rec.label), "path": str(rec.image_path)}


def extract_or_load_highres(
    records: list,
    cache_file: Path,
    size_hw: tuple[int, int],
    extractor: FrozenDINOv2Extractor,
    dml_sess: ort.InferenceSession | None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=False)
        return (
            torch.from_numpy(d["features"].astype(np.float32)),
            torch.from_numpy(d["wav_targets"].astype(np.float32)),
            d["labels"],
            d["masks"],
        )

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    haar = MultiScaleHaarTarget()
    ds = AspectDataset(records, size_hw)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    feats, wavs, labels, masks = [], [], [], []
    inp_name = dml_sess.get_inputs()[0].name if dml_sess is not None else None
    with torch.no_grad():
        for b in dl:
            img = b["image"]
            if dml_sess is not None:
                f_list = [dml_sess.run(None, {inp_name: img[i : i + 1].numpy().astype(np.float32)})[0] for i in range(img.shape[0])]
                f = np.concatenate(f_list, axis=0).astype(np.float16)
            else:
                f = extractor(img).cpu().numpy().astype(np.float16)
            w = haar(img).cpu().numpy().astype(np.float16)
            feats.append(f)
            wavs.append(w)
            labels.append(b["label"].numpy().astype(np.int64))
            masks.append(b["mask"].numpy().astype(np.uint8))

    f_np = np.concatenate(feats, axis=0)
    w_np = np.concatenate(wavs, axis=0)
    y_np = np.concatenate(labels, axis=0)
    m_np = np.concatenate(masks, axis=0)
    np.savez_compressed(cache_file, features=f_np, wav_targets=w_np, labels=y_np, masks=m_np)
    return torch.from_numpy(f_np.astype(np.float32)), torch.from_numpy(w_np.astype(np.float32)), y_np, m_np


def train_eval_variant(
    variant_name: str,
    tr_f: torch.Tensor,
    tr_w: torch.Tensor,
    val_f: torch.Tensor,
    val_w: torch.Tensor,
    cal_f: torch.Tensor,
    cal_w: torch.Tensor,
    te_f: torch.Tensor,
    te_w: torch.Tensor,
    te_y: np.ndarray,
    te_m: np.ndarray,
    use_wavelet: bool,
    score_use_wavelet: bool,
    size_hw: tuple[int, int],
    run_dir: Path,
    seed: int,
    epochs: int = 25,
    batch_size: int = 16,
    force: bool = False,
) -> dict:
    unit_p = run_dir / "metrics" / f"unit_{variant_name}_seed{seed}.json"
    if not force and unit_p.exists():
        print(f"[RESUME] Skipping {variant_name} seed={seed}", flush=True)
        return json.loads(unit_p.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    wav_hw = (size_hw[0] // 4, size_hw[1] // 4)
    head = WaveletReconHead(
        sem_dim=384,
        wav_dim=18,
        hidden_dim=192,
        bottleneck_type="linear_attn",
        use_wavelet=use_wavelet,
        wav_fusion_mode="mse",
        wav_weight=0.35 if score_use_wavelet else 0.0,
        wav_hw=wav_hw,
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    n_tr = tr_f.shape[0]
    best_v, best_st = 1e9, None
    start_ep = 0
    ckpt_p = run_dir / "checkpoints" / f"ckpt_{variant_name}_seed{seed}.pt"
    if not force and ckpt_p.exists():
        st = torch.load(ckpt_p, map_location="cpu")
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        start_ep = int(st["epoch"]) + 1
        best_v = float(st["best_v"])
        best_st = st["best_st"]
        print(f"[RESUME-CKPT] {variant_name} seed={seed} from epoch {start_ep}/{epochs}", flush=True)

    for ep in range(start_ep, epochs):
        head.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            out = head(tr_f[idx], wav_target=tr_w[idx] if use_wavelet else None)
            loss = hard_mining_cosine_loss(out, top_frac=0.10, wav_loss_w=0.50)
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            vl = float(hard_mining_cosine_loss(head(val_f, wav_target=val_w if use_wavelet else None), top_frac=0.10, wav_loss_w=0.50).item())
        if vl < best_v:
            best_v = vl
            best_st = {k: v.cpu().clone() for k, v in head.state_dict().items()}

        if (ep + 1) % 2 == 0 or (ep + 1) == epochs:
            tmp_p = ckpt_p.with_suffix(".pt.tmp")
            torch.save({"epoch": ep, "head": head.state_dict(), "opt": opt.state_dict(), "best_v": best_v, "best_st": best_st}, tmp_p)
            tmp_p.replace(ckpt_p)

    head.load_state_dict(best_st)
    head.eval()

    @torch.no_grad()
    def infer(f_t: torch.Tensor, w_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        sc_l, m_l = [], []
        for i in range(0, f_t.shape[0], 32):
            o = head(f_t[i : i + 32], wav_target=w_t[i : i + 32] if use_wavelet else None)
            am = smooth_anomaly_map(o["amap"], target_size=size_hw, sigma=4.0)
            sc = anomaly_map_to_image_score(am, top_frac=0.01)
            sc_l.append(sc.numpy())
            m_l.append(am.squeeze(1).numpy())
        return np.concatenate(sc_l, axis=0), np.concatenate(m_l, axis=0)

    cal_sc, _ = infer(cal_f, cal_w)
    te_sc, te_maps = infer(te_f, te_w)
    met = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
    met["best_val_loss"] = best_v
    for alpha in [0.01, 0.05, 0.10]:
        tau = split_conformal_threshold(cal_sc, alpha=alpha)
        met[f"sc_alpha_{alpha:.2f}"] = compute_image_metrics(te_y, te_sc, threshold=tau)

    unit_p.write_text(json.dumps(met, indent=2), encoding="utf-8")
    ckpt_p.unlink(missing_ok=True)
    print(f"[DONE] {variant_name:28s} seed={seed} | ImgAUC={met['image_auroc']:.4f} ImgAP={met['image_ap']:.4f} PixAP={met['pixel_ap']:.4f} AUPRO={met['aupro_030']:.4f}", flush=True)
    return met


def eval_trainonly_semscore(run_dir: Path, seeds: list[int], force: bool = False) -> dict:
    cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    out = {}
    for seed in seeds:
        unit_p = run_dir / "metrics" / f"unit_wav_trainonly_semscore_seed{seed}.json"
        if not force and unit_p.exists():
            print(f"[RESUME] Skipping wav_trainonly_semscore seed={seed}", flush=True)
            out[f"seed_{seed}"] = json.loads(unit_p.read_text(encoding="utf-8"))
            continue
        ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / f"kolektorsdd2_seed{seed}_head.pt"
        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.0)
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        head.eval()
        te_npz = np.load(cdir / f"kolektorsdd2_test_seed{seed}.npz")
        te_f = torch.from_numpy(te_npz["features"].astype(np.float32))
        te_w = torch.from_numpy(np.load(cdir / f"kolektorsdd2_test_wav_seed{seed}.npz")["wav_targets"].astype(np.float32))
        with torch.no_grad():
            sc_l, m_l = [], []
            for i in range(0, te_f.shape[0], 32):
                o = head(te_f[i : i + 32], wav_target=te_w[i : i + 32])
                am = smooth_anomaly_map(o["amap"], target_size=224, sigma=4.0)
                sc_l.append(anomaly_map_to_image_score(am, top_frac=0.01).numpy())
                m_l.append(am.squeeze(1).numpy())
        met = evaluate_anomaly_predictions(te_npz["labels"], np.concatenate(sc_l), te_npz["masks"], np.concatenate(m_l))
        unit_p.write_text(json.dumps(met, indent=2), encoding="utf-8")
        out[f"seed_{seed}"] = met
        print(f"[DONE] {'wav_trainonly_semscore':28s} seed={seed} | ImgAUC={met['image_auroc']:.4f} ImgAP={met['image_ap']:.4f} PixAP={met['pixel_ap']:.4f} AUPRO={met['aupro_030']:.4f}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean wavelet controls + 448x168 high-res KSDD2")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--threads", type=int, default=6, help="Safe CPU thread cap (<=6 physical cores on 7640HS)")
    parser.add_argument("--seeds224", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--seeds448", nargs="*", type=int, default=[42, 100, 2026])
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(args.threads)
    seeds = args.seeds224
    run_dir = EXP_ROOT / "runs" / "exp_14_wavelet_controls"
    for sub in ["artifacts", "checkpoints", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    summary = {"224x224_matched_25ep": {}, "448x168_aspect_25ep": {}}


    summary["224x224_matched_25ep"]["wav_trainonly_semscore"] = eval_trainonly_semscore(run_dir, seeds, force=args.force)


    cdir_224 = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    grad_target_fn = MultiScaleGradTarget()

    for vname in ["nowav_linear_attn_25ep", "grad56_linear_attn_25ep"]:
        summary["224x224_matched_25ep"][vname] = {}

    for seed in seeds:
        sp = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=seed, strict_count_check=True)

        cached_224 = {s: np.load(cdir_224 / f"kolektorsdd2_{s}_seed{seed}.npz") for s in ["train", "val", "cal", "test"]}
        tr_f = torch.from_numpy(cached_224["train"]["features"].astype(np.float32))
        val_f = torch.from_numpy(cached_224["val"]["features"].astype(np.float32))
        cal_f = torch.from_numpy(cached_224["cal"]["features"].astype(np.float32))
        te_f = torch.from_numpy(cached_224["test"]["features"].astype(np.float32))
        te_y, te_m = cached_224["test"]["labels"], cached_224["test"]["masks"]

        dummy_tr = torch.zeros((tr_f.shape[0], 1))
        dummy_val = torch.zeros((val_f.shape[0], 1))
        dummy_cal = torch.zeros((cal_f.shape[0], 1))
        dummy_te = torch.zeros((te_f.shape[0], 1))
        summary["224x224_matched_25ep"]["nowav_linear_attn_25ep"][f"seed_{seed}"] = train_eval_variant(
            "nowav_linear_attn_25ep", tr_f, dummy_tr, val_f, dummy_val, cal_f, dummy_cal, te_f, dummy_te,
            te_y, te_m, use_wavelet=False, score_use_wavelet=False, size_hw=(224, 224), run_dir=run_dir, seed=seed, force=args.force
        )


        grad_by_sp = {}
        for s_name in ["train", "val", "cal", "test"]:
            gp = cdir_224 / f"kolektorsdd2_{s_name}_grad_seed{seed}.npz"
            if gp.exists():
                grad_by_sp[s_name] = torch.from_numpy(np.load(gp)["grad_targets"].astype(np.float32))
            else:
                ds_g = AspectDataset(sp[s_name], (224, 224))
                dl_g = DataLoader(ds_g, batch_size=32, shuffle=False, num_workers=0)
                chunks = [grad_target_fn(b["image"]).numpy().astype(np.float16) for b in dl_g]
                arr = np.concatenate(chunks, axis=0)
                np.savez_compressed(gp, grad_targets=arr)
                grad_by_sp[s_name] = torch.from_numpy(arr.astype(np.float32))

        summary["224x224_matched_25ep"]["grad56_linear_attn_25ep"][f"seed_{seed}"] = train_eval_variant(
            "grad56_linear_attn_25ep", tr_f, grad_by_sp["train"], val_f, grad_by_sp["val"], cal_f, grad_by_sp["cal"],
            te_f, grad_by_sp["test"], te_y, te_m, use_wavelet=True, score_use_wavelet=True, size_hw=(224, 224),
            run_dir=run_dir, seed=seed, force=args.force
        )


    if args.seeds448:
        from timm.layers.pos_embed import resample_abs_pos_embed
        ext_hr = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()
        with torch.no_grad():
            pe = resample_abs_pos_embed(ext_hr.backbone.pos_embed, new_size=[32, 12], old_size=[16, 16], num_prefix_tokens=1)
            ext_hr.backbone.pos_embed = torch.nn.Parameter(pe, requires_grad=False)
            ext_hr.backbone.dynamic_img_size = False
            ext_hr.backbone.patch_embed.flatten = True
            ext_hr.backbone.patch_embed.strict_img_size = False
        onnx_hr = run_dir / "artifacts" / "dinov2_448x168_fp32.onnx"
        dummy_hr = torch.randn(1, 3, 448, 168)
        torch.onnx.export(ext_hr, dummy_hr, str(onnx_hr), input_names=["image"], output_names=["features"], opset_version=17, dynamo=False)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        dml_sess = ort.InferenceSession(str(onnx_hr), sess_options=opts, providers=["DmlExecutionProvider"])

        pt_ref = ext_hr(dummy_hr).numpy()
        dml_out = dml_sess.run(None, {dml_sess.get_inputs()[0].name: dummy_hr.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_ref - dml_out)))
        print(f"[HIGHRES 448x168] DINOv2 DML vs PyTorch max_abs_diff = {max_diff:.2e}", flush=True)
        assert max_diff < 1e-3, f"DML extractor mismatch: {max_diff}"

        cdir_hr = EXP_ROOT / "feature_cache" / "kolektorsdd2_448x168"
        summary["448x168_aspect_25ep"]["nowav_448x168"] = {}
        summary["448x168_aspect_25ep"]["wav_448x168"] = {}

        for seed in args.seeds448:
            sp = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=seed, strict_count_check=True)
            tr_f, tr_w, _, _ = extract_or_load_highres(sp["train"], cdir_hr / f"ksdd2_train_seed{seed}.npz", (448, 168), ext_hr, dml_sess)
            val_f, val_w, _, _ = extract_or_load_highres(sp["val"], cdir_hr / f"ksdd2_val_seed{seed}.npz", (448, 168), ext_hr, dml_sess)
            cal_f, cal_w, _, _ = extract_or_load_highres(sp["cal"], cdir_hr / f"ksdd2_cal_seed{seed}.npz", (448, 168), ext_hr, dml_sess)
            te_f, te_w, te_y, te_m = extract_or_load_highres(sp["test"], cdir_hr / f"ksdd2_test_seed{seed}.npz", (448, 168), ext_hr, dml_sess)

            summary["448x168_aspect_25ep"]["nowav_448x168"][f"seed_{seed}"] = train_eval_variant(
                "nowav_448x168", tr_f, tr_w, val_f, val_w, cal_f, cal_w, te_f, te_w,
                te_y, te_m, use_wavelet=False, score_use_wavelet=False, size_hw=(448, 168), run_dir=run_dir, seed=seed, force=args.force
            )
            summary["448x168_aspect_25ep"]["wav_448x168"][f"seed_{seed}"] = train_eval_variant(
                "wav_448x168", tr_f, tr_w, val_f, val_w, cal_f, cal_w, te_f, te_w,
                te_y, te_m, use_wavelet=True, score_use_wavelet=True, size_hw=(448, 168), run_dir=run_dir, seed=seed, force=args.force
            )

        onnx_hr.unlink(missing_ok=True)
    (run_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_14_wavelet_controls\n- Matched 25ep NoWav/Grad56/TrainOnly controls and 448x168 aspect-preserving KSDD2.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_14_wavelet_controls.", encoding="utf-8")
    pack_experiment(run_dir, note="Clean matched wavelet controls (NoWav/Grad56/TrainOnly) and 448x168 aspect-preserving KSDD2")


if __name__ == "__main__":
    main()
