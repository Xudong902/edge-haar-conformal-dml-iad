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


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    run_dir = EXP_ROOT / "runs" / "exp_15_efficientad_dml_audit"
    art_dir = run_dir / "artifacts"
    met_dir = run_dir / "metrics"
    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()


    bb32 = art_dir / "shared_bb_fp32.onnx"
    bb16 = art_dir / "shared_bb_fp16_divsafe.onnx"
    dummy_img = torch.randn(1, 3, 224, 224)
    torch.onnx.export(extractor, dummy_img, str(bb32), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(bb32)), keep_io_types=True, op_block_list=["Div"]), str(bb16))
    s_bb16 = make_dml(bb16)
    b_in = s_bb16.get_inputs()[0].name

    cfgs = [
        ("mvtec_bottle", "mvtec", "bottle", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "bottle_seed42_head.pt"),
        ("mvtec_cable", "mvtec", "cable", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "cable_seed42_head.pt"),
        ("mvtec_metal_nut", "mvtec", "metal_nut", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "metal_nut_seed42_head.pt"),
        ("kolektorsdd2", "ksdd2", "kolektorsdd2", "mse", 0.35, EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"),
    ]

    res = {}
    dummy_sem = extractor(dummy_img)
    for tag, kind, cat, fusion, ww, ckpt in cfgs:
        sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42) if kind == "mvtec" else load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
        val_rec = sp["val"] if kind == "mvtec" else None
        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode=fusion, wav_weight=ww)
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        head.eval()
        val_stats = compute_val_stats_for_head(head, extractor, val_rec) if (fusion == "zscore_cosine" and val_rec) else None

        class _HeadWrap(nn.Module):
            def __init__(self, h, vs):
                super().__init__()
                self.h = h
                self.vs = vs

            def forward(self, sem, img):
                o = self.h(sem, img=img, val_stats=self.vs)
                return smooth_anomaly_map(o["amap"], target_size=224, sigma=4.0)

        hw = _HeadWrap(head, val_stats).eval()
        hd32 = art_dir / f"hd32_{tag}.onnx"
        torch.onnx.export(hw, (dummy_sem, dummy_img), str(hd32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
        s_hd32 = make_dml(hd32)
        h_in0, h_in1 = s_hd32.get_inputs()[0].name, s_hd32.get_inputs()[1].name

        full_pt = ExportableFullDetector(extractor, head, val_stats=val_stats).eval()
        ds = InspectionDataset(sp["test"], img_size=224)
        imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
        labels = np.array([ds[i]["label"] for i in range(len(ds))], dtype=np.int64)
        masks = np.stack([ds[i]["mask"].numpy() for i in range(len(ds))], axis=0)
        inputs_np = [imgs[i : i + 1].numpy().astype(np.float32) for i in range(imgs.shape[0])]

        with torch.no_grad():
            pt_maps = np.concatenate([full_pt(imgs[i : i + 1]).squeeze(1).numpy() for i in range(imgs.shape[0])], axis=0)
        pt_scores = anomaly_map_to_image_score(torch.from_numpy(pt_maps).unsqueeze(1), top_frac=0.01).numpy()


        for _ in range(5):
            s_hd32.run(None, {h_in0: s_bb16.run(None, {b_in: inputs_np[0]})[0], h_in1: inputs_np[0]})
        outs = []
        t0 = time.perf_counter()
        for arr in inputs_np:
            sem = s_bb16.run(None, {b_in: arr})[0]
            outs.append(s_hd32.run(None, {h_in0: sem, h_in1: arr})[0])
        dt = time.perf_counter() - t0
        maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
        scores = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
        met = evaluate_anomaly_predictions(labels, scores, masks, maps)
        met.update({
            "status": "ok",
            "all_finite": bool(np.all(np.isfinite(maps))),
            "mean_ms_per_img": float(dt * 1000.0 / len(inputs_np)),
            "fps": float(len(inputs_np) / dt),
            "rss_mb": float(PROC.memory_info().rss / (1024.0 ** 2)),
            "score_pearson_r": float(np.corrcoef(scores, pt_scores)[0, 1]),
            "pixel_pearson_r": float(np.corrcoef(maps.reshape(-1), pt_maps.reshape(-1))[0, 1]),
            "score_mae": float(np.mean(np.abs(scores - pt_scores))),
            "pixel_mae": float(np.mean(np.abs(maps - pt_maps))),
        })
        res[tag] = met
        print(
            f"[BB16+HD32 {tag:15s}] ms={met['mean_ms_per_img']:.2f} fps={met['fps']:.1f} "
            f"ImgAUC={met['image_auroc']:.4f} PixAP={met['pixel_ap']:.4f} AUPRO={met['aupro_030']:.4f} "
            f"r_img={met['score_pearson_r']:.6f} r_pix={met['pixel_pearson_r']:.6f}",
            flush=True,
        )
        del s_hd32
        hd32.unlink(missing_ok=True)

    del s_bb16
    bb32.unlink(missing_ok=True)
    bb16.unlink(missing_ok=True)
    (met_dir / "unit_dml_bb16_head32_all4.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    sum_p = met_dir / "summary.json"
    if sum_p.exists():
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        s["bb16_head32_all4"] = res
        sum_p.write_text(json.dumps(s, indent=2), encoding="utf-8")
        pack_experiment(run_dir, note="Full 555k DirectML audit + heterogeneous Backbone-FP16/Head-FP32 + EfficientAD-S hardware benchmark")


if __name__ == "__main__":
    main()
