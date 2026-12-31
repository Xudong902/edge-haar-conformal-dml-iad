import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.transformers.float16 import convert_float_to_float16

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from datasets import InspectionDataset, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from verify_dml_parity import ExportableFullDetector, compute_val_stats_for_head


def make_dml(p: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), sess_options=opts, providers=["DmlExecutionProvider"])


class HeadWrap(nn.Module):
    def __init__(self, head, val_stats):
        super().__init__()
        self.h = head
        self.vs = val_stats

    def forward(self, sem, img):
        return smooth_anomaly_map(self.h(sem, img=img, val_stats=self.vs)["amap"], target_size=224, sigma=4.0)


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    art_dir = EXP_ROOT / "runs" / "exp_18_head_fp16_bisect" / "artifacts"
    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()

    sp_b = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", "bottle", seed=42)
    head_b = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
    head_b.load_state_dict(torch.load(EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt", map_location="cpu"))
    vstats_b = compute_val_stats_for_head(head_b, extractor, sp_b["val"])

    ds_b = InspectionDataset(sp_b["test"], img_size=224)
    imgs_b = torch.stack([ds_b[i]["image"] for i in range(len(ds_b))], dim=0)
    labels_b = np.array([ds_b[i]["label"] for i in range(len(ds_b))], dtype=np.int64)
    masks_b = np.stack([ds_b[i]["mask"].numpy() for i in range(len(ds_b))], axis=0)
    with torch.no_grad():
        sems_b = [extractor(imgs_b[i : i + 1]) for i in range(len(ds_b))]
        pt_maps_b = np.concatenate([smooth_anomaly_map(head_b(sems_b[i], img=imgs_b[i : i + 1], val_stats=vstats_b)["amap"], 224, 4.0).squeeze(1).numpy() for i in range(len(ds_b))], axis=0)
    pt_scores_b = anomaly_map_to_image_score(torch.from_numpy(pt_maps_b).unsqueeze(1), top_frac=0.01).numpy()
    inps = [(sems_b[i].numpy().astype(np.float32), imgs_b[i : i + 1].numpy().astype(np.float32)) for i in range(len(ds_b))]


    hd32 = art_dir / "bottle_hd32_tmp.onnx"
    torch.onnx.export(HeadWrap(head_b, vstats_b).eval(), (sems_b[0], imgs_b[:1]), str(hd32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)


    m = onnx.load(str(hd32))
    print("=== Reciprocal & Div & Clip nodes ===")
    for n in m.graph.node:
        if n.op_type in ("Reciprocal", "Div", "ReduceL2", "Clip"):
            print(f"  {n.op_type:10s} name={n.name} outputs={list(n.output)}")

    configs = [
        ("head_fp16_Div", ["Div"]),
        ("head_fp16_Recip", ["Reciprocal"]),
        ("head_fp16_Div_Recip", ["Div", "Reciprocal"]),
        ("head_fp16_Div_Recip_ReduceL2", ["Div", "Reciprocal", "ReduceL2"]),
        ("head_fp16_Div_Recip_MatMul", ["Div", "Reciprocal", "MatMul"]),
        ("head_fp16_Div_Recip_MM_RS", ["Div", "Reciprocal", "MatMul", "ReduceSum"]),
    ]
    res = {}
    for label, bl in configs:
        p = art_dir / f"{label}.onnx"
        onnx.save(convert_float_to_float16(onnx.load(str(hd32)), keep_io_types=True, op_block_list=bl), str(p))
        s = make_dml(p)
        n0, n1 = s.get_inputs()[0].name, s.get_inputs()[1].name
        for _ in range(3):
            s.run(None, {n0: inps[0][0], n1: inps[0][1]})
        t0 = time.perf_counter()
        outs = [s.run(None, {n0: a, n1: b})[0] for a, b in inps]
        ms = (time.perf_counter() - t0) * 1000.0 / len(inps)
        maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
        if not np.all(np.isfinite(maps)):
            r = {"status": "nonfinite", "n_nf": int(np.sum(~np.isfinite(maps))), "ms": float(ms)}
        else:
            sc = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
            met = evaluate_anomaly_predictions(labels_b, sc, masks_b, maps)
            r = {
                "status": "ok",
                "ms": float(ms),
                "pixel_ap": float(met["pixel_ap"]),
                "aupro_030": float(met["aupro_030"]),
                "r_img": float(np.corrcoef(sc, pt_scores_b)[0, 1]),
                "r_pix": float(np.corrcoef(maps.reshape(-1), pt_maps_b.reshape(-1))[0, 1]),
                "pixel_mae": float(np.mean(np.abs(maps - pt_maps_b))),
                "max_abs_diff": float(np.max(np.abs(maps - pt_maps_b))),
            }
        res[label] = r
        print(f"[{label:28s}] {r}", flush=True)
        p.unlink(missing_ok=True)


    with torch.no_grad():
        sem_all = torch.cat(sems_b, dim=0)
        x32 = head_b.proj_in(torch.nn.functional.normalize(sem_all, dim=1))
        b0 = head_b.blocks[0]
        b1 = head_b.blocks[1]
        y32 = b0(x32)
        for bi, blk in enumerate([b0, b1]):
            inp = x32 if bi == 0 else y32
            b_, c_, h_, w_ = inp.shape
            n_ = h_ * w_
            qkv = blk.qkv(inp).view(b_, 3, blk.num_heads, blk.head_dim, n_)
            q = torch.nn.functional.elu(qkv[:, 0]) + 1.0
            k = torch.nn.functional.elu(qkv[:, 1]) + 1.0
            v = qkv[:, 2]
            kv = torch.matmul(k, v.transpose(-2, -1))
            den = torch.matmul(k.sum(dim=-1, keepdim=True).transpose(-2, -1), q) + 1e-6
            out_fp32 = torch.matmul(q.transpose(-2, -1), kv).transpose(-2, -1) * (1.0 / den)

            q16, k16, v16 = q.half(), k.half(), v.half()
            kv16 = torch.matmul(k16, v16.transpose(-2, -1))
            den16 = torch.matmul(k16.sum(dim=-1, keepdim=True).transpose(-2, -1), q16) + 1e-6
            z16 = (1.0 / den16)
            out16 = torch.matmul(q16.transpose(-2, -1), kv16).transpose(-2, -1) * z16
            print(f"[LA blk{bi}] kv16_fin={bool(torch.all(torch.isfinite(kv16)))} kv_max={float(kv.abs().max()):.1f} | den16_fin={bool(torch.all(torch.isfinite(den16)))} z16_min={float(z16.abs().min()):.3e} | out16_fin={bool(torch.all(torch.isfinite(out16)))} out16_r={float(np.corrcoef(out_fp32.flatten().numpy(), out16.float().flatten().numpy())[0,1]) if torch.all(torch.isfinite(out16)) else 'NaN'}", flush=True)


    full_m = ExportableFullDetector(extractor, head_b, val_stats=vstats_b).eval()
    f32 = art_dir / "full_b32_tmp.onnx"
    torch.onnx.export(full_m, imgs_b[:1], str(f32), input_names=["image"], output_names=["amap"], opset_version=17, dynamo=False)
    for label, bl in [("full_Div_Recip", ["Div", "Reciprocal"]), ("full_Div_Recip_ReduceL2", ["Div", "Reciprocal", "ReduceL2"])]:
        fp = art_dir / f"{label}.onnx"
        onnx.save(convert_float_to_float16(onnx.load(str(f32)), keep_io_types=True, op_block_list=bl), str(fp))
        s = make_dml(fp)
        nm = s.get_inputs()[0].name
        arrs = [imgs_b[i : i + 1].numpy().astype(np.float32) for i in range(len(ds_b))]
        for _ in range(3):
            s.run(None, {nm: arrs[0]})
        t0 = time.perf_counter()
        outs = [s.run(None, {nm: a})[0] for a in arrs]
        ms = (time.perf_counter() - t0) * 1000.0 / len(arrs)
        maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
        sc = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
        met = evaluate_anomaly_predictions(labels_b, sc, masks_b, maps)
        r = {
            "status": "ok" if np.all(np.isfinite(maps)) else "nonfinite",
            "ms": float(ms),
            "fps": float(1000.0 / ms),
            "pixel_ap": float(met["pixel_ap"]),
            "aupro_030": float(met["aupro_030"]),
            "r_img": float(np.corrcoef(sc, pt_scores_b)[0, 1]),
            "r_pix": float(np.corrcoef(maps.reshape(-1), pt_maps_b.reshape(-1))[0, 1]),
            "pixel_mae": float(np.mean(np.abs(maps - pt_maps_b))),
        }
        res[label] = r
        print(f"[{label:28s}] {r}", flush=True)
        fp.unlink(missing_ok=True)
    f32.unlink(missing_ok=True)
    hd32.unlink(missing_ok=True)

    out_p = EXP_ROOT / "runs" / "exp_18_head_fp16_bisect" / "metrics" / "reciprocal_fix.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
