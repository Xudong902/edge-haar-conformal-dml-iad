import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.transformers.float16 import convert_float_to_float16

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment
from verify_dml_parity import ExportableFullDetector, compute_val_stats_for_head

PROC = psutil.Process()


def make_dml(p: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), sess_options=opts, providers=["DmlExecutionProvider"])


class HeadWrap(nn.Module):
    def __init__(self, head: WaveletReconHead, val_stats):
        super().__init__()
        self.h = head
        self.vs = val_stats

    def forward(self, sem: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        o = self.h(sem, img=img, val_stats=self.vs)
        return smooth_anomaly_map(o["amap"], target_size=224, sigma=4.0)


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_18_head_fp16_bisect"
    art_dir = run_dir / "artifacts"
    met_dir = run_dir / "metrics"
    for d in [art_dir, met_dir, run_dir / "logs"]:
        d.mkdir(parents=True, exist_ok=True)

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()


    sp_b = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", "bottle", seed=42)
    head_b = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25)
    head_b.load_state_dict(torch.load(EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt", map_location="cpu"))
    head_b.eval()
    vstats_b = compute_val_stats_for_head(head_b, extractor, sp_b["val"])

    ds_b = InspectionDataset(sp_b["test"], img_size=224)
    imgs_b = torch.stack([ds_b[i]["image"] for i in range(len(ds_b))], dim=0)
    labels_b = np.array([ds_b[i]["label"] for i in range(len(ds_b))], dtype=np.int64)
    masks_b = np.stack([ds_b[i]["mask"].numpy() for i in range(len(ds_b))], axis=0)
    with torch.no_grad():
        sems_b = [extractor(imgs_b[i : i + 1]) for i in range(len(ds_b))]
        pt_maps_b = np.concatenate([smooth_anomaly_map(head_b(sems_b[i], img=imgs_b[i : i + 1], val_stats=vstats_b)["amap"], 224, 4.0).squeeze(1).numpy() for i in range(len(ds_b))], axis=0)
    pt_scores_b = anomaly_map_to_image_score(torch.from_numpy(pt_maps_b).unsqueeze(1), top_frac=0.01).numpy()
    pt_ref = evaluate_anomaly_predictions(labels_b, pt_scores_b, masks_b, pt_maps_b)


    tensor_ranges = {}
    cfgs_info = [
        ("mvtec_bottle", "mvtec", "bottle", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt"),
        ("mvtec_cable", "mvtec", "cable", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/cable_seed42_head.pt"),
        ("mvtec_metal_nut", "mvtec", "metal_nut", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/metal_nut_seed42_head.pt"),
        ("kolektorsdd2", "ksdd2", "kolektorsdd2", "mse", 0.35, EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/artifacts/kolektorsdd2_seed42_head.pt"),
    ]
    for tag, kind, cat, fusion, ww, ckpt in cfgs_info:
        sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42) if kind == "mvtec" else load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
        h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode=fusion, wav_weight=ww).eval()
        h.load_state_dict(torch.load(ckpt, map_location="cpu"))
        vs = compute_val_stats_for_head(h, extractor, sp["val"]) if fusion == "zscore_cosine" else None
        ds = InspectionDataset(sp["test"][: min(83, len(sp["test"]))], img_size=224)
        imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
        with torch.no_grad():
            sem = extractor(imgs)
            o = h(sem, img=imgs, val_stats=vs)
            wt = o["wav_target"]
            pw = o["pred_wav"]
            wt_norm = wt.norm(dim=1)
            pw_norm = pw.norm(dim=1)

            x = h.proj_in(F.normalize(sem, dim=1))
            den_mins, den_maxs, kv_maxs = [], [], []
            for blk in h.blocks:
                b, c, hh, ww_s = x.shape
                qkv = blk.qkv(x).view(b, 3, blk.num_heads, blk.head_dim, hh * ww_s)
                q = F.elu(qkv[:, 0]) + 1.0
                k = F.elu(qkv[:, 1]) + 1.0
                v = qkv[:, 2]
                kv = torch.matmul(k, v.transpose(-2, -1))
                den = torch.matmul(k.sum(dim=-1, keepdim=True).transpose(-2, -1), q)
                den_mins.append(float(den.min()))
                den_maxs.append(float(den.max()))
                kv_maxs.append(float(kv.abs().max()))
                x = blk(x)
            tensor_ranges[tag] = {
                "val_stats": list(vs) if vs else None,
                "wav_target_min_norm": float(wt_norm.min()),
                "wav_target_pct01_norm": float(torch.quantile(wt_norm.flatten(), 0.01)),
                "wav_target_pct05_norm": float(torch.quantile(wt_norm.flatten(), 0.05)),
                "wav_target_max_abs": float(wt.abs().max()),
                "pred_wav_min_norm": float(pw_norm.min()),
                "pred_wav_max_abs": float(pw.abs().max()),
                "amap_max_abs": float(o["amap"].abs().max()),
                "amap_min": float(o["amap"].min()),
                "amap_max": float(o["amap"].max()),
                "linattn_den_min": min(den_mins),
                "linattn_den_max": max(den_maxs),
                "linattn_kv_max_abs": max(kv_maxs),
                "frac_wt_below_fp16_subnorm": float((wt_norm < 1e-4).float().mean()),
            }
            print(f"[Ranges {tag:15s}] wt_min_norm={wt_norm.min():.3e} (p01={tensor_ranges[tag]['wav_target_pct01_norm']:.3e}) pw_min={pw_norm.min():.3e} | amap=[{o['amap'].min():.2f},{o['amap'].max():.2f}] | linattn_den=[{min(den_mins):.1f},{max(den_maxs):.1f}] kv_max={max(kv_maxs):.1f}", flush=True)


    hd_fp32 = art_dir / "bottle_head_fp32.onnx"
    hw = HeadWrap(head_b, vstats_b).eval()
    torch.onnx.export(hw, (sems_b[0], imgs_b[:1]), str(hd_fp32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
    m_head = onnx.load(str(hd_fp32))
    op_counts: dict[str, int] = {}
    for n in m_head.graph.node:
        op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
    print(f"[Head ONNX ops] {op_counts}", flush=True)


    inps = [(sems_b[i].numpy().astype(np.float32), imgs_b[i : i + 1].numpy().astype(np.float32)) for i in range(len(ds_b))]
    def eval_head_onnx(onnx_p: Path) -> dict:
        s = make_dml(onnx_p)
        n0, n1 = s.get_inputs()[0].name, s.get_inputs()[1].name
        for _ in range(3):
            s.run(None, {n0: inps[0][0], n1: inps[0][1]})
        t0 = time.perf_counter()
        outs = [s.run(None, {n0: a, n1: b})[0] for a, b in inps]
        ms = (time.perf_counter() - t0) * 1000.0 / len(inps)
        maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
        if not np.all(np.isfinite(maps)):
            return {"status": "nonfinite", "n_nf": int(np.sum(~np.isfinite(maps))), "ms": float(ms)}
        sc = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
        met = evaluate_anomaly_predictions(labels_b, sc, masks_b, maps)
        r_pix = float(np.corrcoef(maps.reshape(-1), pt_maps_b.reshape(-1))[0, 1])
        r_img = float(np.corrcoef(sc, pt_scores_b)[0, 1])
        return {
            "status": "ok",
            "ms": float(ms),
            "pixel_ap": float(met["pixel_ap"]),
            "aupro_030": float(met["aupro_030"]),
            "r_img": r_img,
            "r_pix": r_pix,
            "pixel_mae": float(np.mean(np.abs(maps - pt_maps_b))),
            "max_abs_diff": float(np.max(np.abs(maps - pt_maps_b))),
        }


    test_blocks = [
        ("head_fp32", None),
        ("head_fp16_pure", []),
        ("keep_Div", ["Div"]),
        ("keep_ReduceL2", ["ReduceL2"]),
        ("keep_ReduceSum", ["ReduceSum"]),
        ("keep_MatMul", ["MatMul"]),
        ("keep_Conv", ["Conv"]),
        ("keep_Mul", ["Mul"]),
        ("keep_Sub", ["Sub"]),
        ("keep_Add", ["Add"]),
        ("keep_Pow", ["Pow"]),
        ("keep_Sqrt", ["Sqrt"]),
        ("keep_Elu", ["Elu"]),
        ("keep_Erf", ["Erf"]),
        ("keep_Resize", ["Resize"]),
        ("keep_Clip", ["Clip"]),
        ("keep_Div_Sub_Mul", ["Div", "Sub", "Mul"]),
        ("keep_Div_ReduceL2_Pow_Sqrt", ["Div", "ReduceL2", "Pow", "Sqrt"]),
        ("keep_Div_MatMul_ReduceSum", ["Div", "MatMul", "ReduceSum"]),
    ]
    bisect_results = {}
    for label, blocklist in test_blocks:
        if blocklist is None:
            r = eval_head_onnx(hd_fp32)
        else:
            p = art_dir / f"hd_{label}.onnx"
            onnx.save(convert_float_to_float16(onnx.load(str(hd_fp32)), keep_io_types=True, op_block_list=blocklist), str(p))
            r = eval_head_onnx(p)
            p.unlink(missing_ok=True)
        bisect_results[label] = r
        print(f"[HeadBisect {label:28s}] {r}", flush=True)


    node_err_summary = []

    with torch.no_grad():
        sem_b0 = torch.cat(sems_b, dim=0)
        h_fp16 = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
        h_fp16.load_state_dict(head_b.state_dict())
        h_fp16 = h_fp16.half()
        o32 = head_b(sem_b0, img=imgs_b, val_stats=vstats_b)
        o16 = h_fp16(sem_b0.half(), img=imgs_b.half(), val_stats=vstats_b)
        py_diff = {}
        for k in ["recon_sem", "sem_err", "pred_wav", "wav_target", "wav_err", "amap"]:
            t32 = o32[k].float()
            t16 = o16[k].float()
            fin = bool(torch.all(torch.isfinite(t16)))
            py_diff[k] = {
                "finite": fin,
                "mae": float((t32 - t16).abs().mean()) if fin else None,
                "max_abs": float((t32 - t16).abs().max()) if fin else None,
                "r": float(np.corrcoef(t32.flatten().numpy(), t16.flatten().numpy())[0, 1]) if fin else None,
            }
            print(f"[PT CPU FP16 diff {k:12s}] {py_diff[k]}", flush=True)

        x32 = head_b.proj_in(F.normalize(sem_b0, dim=1))
        x16 = h_fp16.proj_in(F.normalize(sem_b0.half(), dim=1))
        blk_diffs = {}
        for bi, (b32, b16) in enumerate(zip(head_b.blocks, h_fp16.blocks)):
            x32 = b32(x32)
            x16 = b16(x16)
            fin = bool(torch.all(torch.isfinite(x16)))
            blk_diffs[f"block_{bi}"] = {
                "finite": fin,
                "mae": float((x32 - x16.float()).abs().mean()) if fin else None,
                "max_abs": float((x32 - x16.float()).abs().max()) if fin else None,
                "r": float(np.corrcoef(x32.flatten().numpy(), x16.float().flatten().numpy())[0, 1]) if fin else None,
                "max_val_fp32": float(x32.abs().max()),
            }
            print(f"[PT CPU FP16 block_{bi}] {blk_diffs[f'block_{bi}']}", flush=True)


        wt32 = head_b.haar_target(imgs_b)
        pw32 = o32["pred_wav"]
        we32 = 1.0 - (F.normalize(pw32, dim=1) * F.normalize(wt32, dim=1)).sum(dim=1, keepdim=True)
        wt16 = wt32.half()
        pw16 = pw32.half()
        we16_eps12 = 1.0 - (F.normalize(pw16, dim=1, eps=1e-12) * F.normalize(wt16, dim=1, eps=1e-12)).sum(dim=1, keepdim=True)
        we16_eps4 = 1.0 - (F.normalize(pw16, dim=1, eps=1e-4) * F.normalize(wt16, dim=1, eps=1e-4)).sum(dim=1, keepdim=True)
        cos_eps_test = {
            "eps_1e12_r": float(np.corrcoef(we32.flatten().numpy(), we16_eps12.float().flatten().numpy())[0, 1]),
            "eps_1e12_max_abs": float((we32 - we16_eps12.float()).abs().max()),
            "eps_1e12_finite": bool(torch.all(torch.isfinite(we16_eps12))),
            "eps_1e4_r": float(np.corrcoef(we32.flatten().numpy(), we16_eps4.float().flatten().numpy())[0, 1]),
            "eps_1e4_max_abs": float((we32 - we16_eps4.float()).abs().max()),
            "eps_1e4_finite": bool(torch.all(torch.isfinite(we16_eps4))),
            "frac_wt_exact_zero": float((wt16.norm(dim=1) == 0).float().mean()),
            "frac_wt_lt_1e3": float((wt16.norm(dim=1) < 1e-3).float().mean()),
        }
        print(f"[Cosine eps test] {cos_eps_test}", flush=True)


    hd_fp32.unlink(missing_ok=True)

    res = {
        "pt_ref_bottle": pt_ref,
        "tensor_ranges": tensor_ranges,
        "head_onnx_ops": op_counts,
        "head_bisect_dml": bisect_results,
        "pt_cpu_fp16_component_diff": py_diff,
        "pt_cpu_fp16_block_diff": blk_diffs,
        "cosine_eps_test_bottle": cos_eps_test,
    }
    (met_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_18_head_fp16_bisect\n- Sub-operator bisection of MVTec Bottle FP16 head degradation.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_18_head_fp16_bisect.", encoding="utf-8")
    pack_experiment(run_dir, note="Exact sub-operator bisection of Bottle FP16 head degradation")


if __name__ == "__main__":
    main()
