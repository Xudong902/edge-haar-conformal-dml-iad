import argparse
import ctypes
import gc
import json
import subprocess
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
import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))
sys.path.insert(0, str(EXP_ROOT / ".cache" / "efficientad"))

from backbone import FrozenDINOv2Extractor
from common import get_autoencoder, get_pdn_small
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score
from pack_exp import pack_experiment
from verify_dml_parity import ExportableFullDetector, compute_val_stats_for_head

PROC = psutil.Process()


def get_rss_mb() -> float:
    return float(PROC.memory_info().rss / (1024.0 * 1024.0))


class EfficientADSWrapper(nn.Module):

    def __init__(self, teacher_weights: Path) -> None:
        super().__init__()
        self.teacher = get_pdn_small(384)
        self.teacher.load_state_dict(torch.load(teacher_weights, map_location="cpu"))
        self.student = get_pdn_small(768)
        self.ae = get_autoencoder(384)
        self.register_buffer("t_mean", torch.zeros(1, 384, 1, 1))
        self.register_buffer("t_std", torch.ones(1, 384, 1, 1))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        t_out = (self.teacher(img) - self.t_mean) / self.t_std
        s_out = self.student(img)
        ae_out = self.ae(img)
        map_st = torch.mean((t_out - s_out[:, :384]) ** 2, dim=1, keepdim=True)
        map_ae = torch.mean((ae_out - s_out[:, 384:]) ** 2, dim=1, keepdim=True)
        map_comb = 0.5 * map_st + 0.5 * map_ae
        map_comb = F.pad(map_comb, (4, 4, 4, 4))
        return F.interpolate(map_comb, size=(256, 256), mode="bilinear", align_corners=False)


def benchmark_ort_session(sess: ort.InferenceSession, inputs_np: list[np.ndarray], warmup: int = 5) -> tuple[list[np.ndarray], float, float]:
    inp_name = sess.get_inputs()[0].name
    for _ in range(min(warmup, len(inputs_np))):
        sess.run(None, {inp_name: inputs_np[0]})
    rss_before = get_rss_mb()
    rss_peak = rss_before
    outs = []
    t0 = time.perf_counter()
    for arr in inputs_np:
        outs.append(sess.run(None, {inp_name: arr})[0])
    dt = time.perf_counter() - t0
    rss_peak = max(rss_peak, get_rss_mb())
    ms_per_img = dt * 1000.0 / len(inputs_np)
    return outs, float(ms_per_img), float(rss_peak)


def make_ort_session(onnx_path: Path, provider: str, threads: int | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None and provider == "CPUExecutionProvider":
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=[provider])


def eval_arrays(outputs: list[np.ndarray], labels: np.ndarray, masks: np.ndarray, pt_maps: np.ndarray, pt_scores: np.ndarray, ms_img: float, rss_mb: float) -> dict:
    maps = np.concatenate([o[:, 0, :, :] for o in outputs], axis=0)
    if not np.all(np.isfinite(maps)):
        n_nf = int(np.sum(~np.isfinite(maps)))
        img_nf = int(np.sum(~np.all(np.isfinite(maps), axis=(1, 2))))
        return {
            "status": "nonfinite_output",
            "nonfinite_elements": n_nf,
            "total_elements": int(maps.size),
            "nonfinite_images": img_nf,
            "n_images": int(maps.shape[0]),
            "mean_ms_per_img": ms_img,
            "fps": float(1000.0 / ms_img),
            "rss_mb": rss_mb,
        }
    scores = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
    met = evaluate_anomaly_predictions(labels, scores, masks, maps)
    r_img = float(np.corrcoef(scores, pt_scores)[0, 1]) if np.std(scores) > 1e-12 else 0.0
    r_pix = float(np.corrcoef(maps.reshape(-1), pt_maps.reshape(-1))[0, 1]) if np.std(maps) > 1e-12 else 0.0
    met.update({
        "status": "ok",
        "mean_ms_per_img": ms_img,
        "fps": float(1000.0 / ms_img),
        "rss_mb": rss_mb,
        "score_pearson_r": r_img,
        "pixel_pearson_r": r_pix,
        "score_mae": float(np.mean(np.abs(scores - pt_scores))),
        "score_max_abs_diff": float(np.max(np.abs(scores - pt_scores))),
        "pixel_mae": float(np.mean(np.abs(maps - pt_maps))),
    })
    return met


def run_padim_and_component_audit(extractor: FrozenDINOv2Extractor, art_dir: Path, met_dir: Path, force: bool = False) -> dict:
    unit_p = met_dir / "unit_padim_audit.json"
    if not force and unit_p.exists():
        print("[RESUME] Skipping padim_audit", flush=True)
        return json.loads(unit_p.read_text(encoding="utf-8"))
    ks_head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
    ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"
    ks_head.load_state_dict(torch.load(ckpt, map_location="cpu"))


    n_patches = 256
    padim_stats = {}
    for d in [128, 100]:
        floats = n_patches * d + n_patches * d * d
        mb_per_cls = floats * 4 / (1024.0 * 1024.0)

        feat = torch.randn(1, 384, 16, 16)
        idx = torch.arange(d)
        mu = torch.zeros(n_patches, d)
        cov_inv = torch.eye(d).unsqueeze(0).repeat(n_patches, 1, 1)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(200):
                p = feat[0, idx].permute(1, 2, 0).reshape(n_patches, d)
                diff = p - mu
                dist = torch.einsum("pd,pde,pe->p", diff, cov_inv, diff).clamp_min(0.0).sqrt()
        ms_scorer = (time.perf_counter() - t0) * 1000.0 / 200.0
        padim_stats[f"padim_d{d}"] = {
            "d": d,
            "floats_per_class": int(floats),
            "state_mb_per_class": float(mb_per_cls),
            "state_mb_15_classes": float(mb_per_cls * 15.0),
            "scorer_cpu_ms_per_img": float(ms_scorer),
        }


    bb_onnx = art_dir / "dinov2_s14_only.onnx"
    dummy_img = torch.randn(1, 3, 224, 224)
    torch.onnx.export(extractor, dummy_img, str(bb_onnx), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
    sess_bb_cpu = make_ort_session(bb_onnx, "CPUExecutionProvider")
    sess_bb_dml = make_ort_session(bb_onnx, "DmlExecutionProvider")
    x_np = [dummy_img.numpy() for _ in range(50)]
    _, ms_bb_cpu, _ = benchmark_ort_session(sess_bb_cpu, x_np, warmup=5)
    _, ms_bb_dml, _ = benchmark_ort_session(sess_bb_dml, x_np, warmup=5)
    bb_onnx.unlink(missing_ok=True)


    dummy_sem = torch.randn(1, 384, 16, 16)
    head_ms = {}
    for nt in [4, 12]:
        torch.set_num_threads(nt)
        with torch.no_grad():
            ks_head(dummy_sem, img=dummy_img)
            t0 = time.perf_counter()
            for _ in range(200):
                ks_head(dummy_sem, img=dummy_img)
            head_ms[f"pytorch_cpu_{nt}t_ms"] = float((time.perf_counter() - t0) * 1000.0 / 200.0)


    bank = torch.randn(4096, 384)
    q = torch.randn(256, 384)
    with torch.no_grad():
        torch.cdist(q, bank).min(dim=1)
        t0 = time.perf_counter()
        for _ in range(200):
            torch.cdist(q, bank).min(dim=1)
        pc_ms = float((time.perf_counter() - t0) * 1000.0 / 200.0)

    torch.set_num_threads(6)
    res = {
        "backbone_dinov2_params": int(sum(p.numel() for p in extractor.parameters())),
        "backbone_dinov2_fp32_mb": float(sum(p.numel() for p in extractor.parameters()) * 4 / (1024.0 ** 2)),
        "backbone_onnx_cpu_fp32_ms": float(ms_bb_cpu),
        "backbone_onnx_dml_fp32_ms": float(ms_bb_dml),
        "ours_head_params": int(sum(p.numel() for p in ks_head.parameters())),
        "ours_head_state_mb_per_class": float(sum(p.numel() for p in ks_head.parameters()) * 4 / (1024.0 ** 2)),
        "ours_head_scorer_ms": head_ms,
        "patchcore_coreset_mb": float(4096 * 384 * 4 / (1024.0 ** 2)),
        "patchcore_scorer_cpu_12t_ms": float(pc_ms),
        **padim_stats,
    }
    unit_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_dml_555k_audit(extractor: FrozenDINOv2Extractor, art_dir: Path, met_dir: Path, force: bool = False) -> dict:
    datasets_cfg = [
        ("mvtec_bottle", "mvtec", "bottle", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "bottle_seed42_head.pt"),
        ("mvtec_cable", "mvtec", "cable", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "cable_seed42_head.pt"),
        ("mvtec_metal_nut", "mvtec", "metal_nut", "zscore_cosine", 0.25, EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / "metal_nut_seed42_head.pt"),
        ("kolektorsdd2", "ksdd2", "kolektorsdd2", "mse", 0.35, EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"),
    ]

    results = {}
    for tag, kind, cat, fusion, ww, ckpt in datasets_cfg:
        unit_p = met_dir / f"unit_dml_{tag}.json"
        if not force and unit_p.exists():
            print(f"[RESUME] Skipping dml_{tag}", flush=True)
            results[tag] = json.loads(unit_p.read_text(encoding="utf-8"))
            continue
        if kind == "mvtec":
            sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42)
            val_records = sp["val"]
        else:
            sp = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
            val_records = None

        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode=fusion, wav_weight=ww)
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        head.eval()
        val_stats = compute_val_stats_for_head(head, extractor, val_records) if (fusion == "zscore_cosine" and val_records) else None
        full_model = ExportableFullDetector(extractor, head, val_stats=val_stats).eval()

        ds = InspectionDataset(sp["test"], img_size=224)
        imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
        labels = np.array([ds[i]["label"] for i in range(len(ds))], dtype=np.int64)
        masks = np.stack([ds[i]["mask"].numpy() for i in range(len(ds))], axis=0)
        inputs_np = [imgs[i : i + 1].numpy().astype(np.float32) for i in range(imgs.shape[0])]

        entry = {"n_test": int(imgs.shape[0]), "total_params": int(sum(p.numel() for p in full_model.parameters()))}


        pt_maps_ref = None
        pt_scores_ref = None
        for nt in [4, 12]:
            torch.set_num_threads(nt)
            with torch.no_grad():
                full_model(imgs[:1])
                t0 = time.perf_counter()
                maps_l = [full_model(imgs[i : i + 1]).squeeze(1).numpy() for i in range(imgs.shape[0])]
                dt = time.perf_counter() - t0
            maps_np = np.concatenate(maps_l, axis=0)
            scores_np = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
            if pt_maps_ref is None:
                pt_maps_ref, pt_scores_ref = maps_np, scores_np
            met = evaluate_anomaly_predictions(labels, scores_np, masks, maps_np)
            met.update({"status": "ok", "mean_ms_per_img": float(dt * 1000.0 / imgs.shape[0]), "fps": float(imgs.shape[0] / dt), "rss_mb": get_rss_mb()})
            entry[f"pytorch_cpu_{nt}t"] = met


        fp32_p = art_dir / f"{tag}_fp32.onnx"
        int8_p = art_dir / f"{tag}_int8.onnx"
        fp16_pure_p = art_dir / f"{tag}_fp16_pure.onnx"
        fp16_div_p = art_dir / f"{tag}_fp16_div.onnx"
        fp16_mix7_p = art_dir / f"{tag}_fp16_mix7.onnx"

        torch.onnx.export(full_model, imgs[:1], str(fp32_p), input_names=["image"], output_names=["amap"], opset_version=17, dynamo=False)
        m32 = onnx.load(str(fp32_p))
        onnx.save(convert_float_to_float16(m32, keep_io_types=True), str(fp16_pure_p))
        onnx.save(convert_float_to_float16(onnx.load(str(fp32_p)), keep_io_types=True, op_block_list=["Div"]), str(fp16_div_p))
        onnx.save(
            convert_float_to_float16(
                onnx.load(str(fp32_p)),
                min_positive_val=1e-4,
                max_finite_val=1e4,
                keep_io_types=True,
                op_block_list=["LayerNormalization", "ReduceMean", "Pow", "Sqrt", "Div", "InstanceNormalization", "Softmax"],
            ),
            str(fp16_mix7_p),
        )
        try:
            quantize_dynamic(str(fp32_p), str(int8_p), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        except Exception as exc:
            print(f"[WARN] INT8 quantize failed on {tag}: {exc}", flush=True)

        configs = [
            ("onnx_cpu_fp32", fp32_p, "CPUExecutionProvider"),
            ("onnx_cpu_int8", int8_p, "CPUExecutionProvider"),
            ("dml_fp32", fp32_p, "DmlExecutionProvider"),
            ("dml_fp16_pure", fp16_pure_p, "DmlExecutionProvider"),
            ("dml_fp16_div_only", fp16_div_p, "DmlExecutionProvider"),
            ("dml_fp16_mixed7", fp16_mix7_p, "DmlExecutionProvider"),
        ]
        for cname, opath, prov in configs:
            if not opath.exists():
                continue
            sess = make_ort_session(opath, prov)
            outs, ms_img, rss_mb = benchmark_ort_session(sess, inputs_np, warmup=5)
            entry[cname] = eval_arrays(outs, labels, masks, pt_maps_ref, pt_scores_ref, ms_img, rss_mb)
            print(
                f"[AUDIT {tag:15s} | {cname:18s}] status={entry[cname]['status']} "
                f"ms={entry[cname]['mean_ms_per_img']:.2f} "
                f"PixAP={entry[cname].get('pixel_ap', -1):.4f} r_pix={entry[cname].get('pixel_pearson_r', -1):.5f}",
                flush=True,
            )
            del sess
            gc.collect()


        if tag == "mvtec_bottle":
            class _HeadWrap(nn.Module):
                def __init__(self, h, vs):
                    super().__init__()
                    self.h = h
                    self.vs = vs

                def forward(self, sem, img):
                    from model import smooth_anomaly_map
                    o = self.h(sem, img=img, val_stats=self.vs)
                    return smooth_anomaly_map(o["amap"], target_size=224, sigma=4.0)

            hw = _HeadWrap(head, val_stats).eval()
            dummy_s = extractor(imgs[:1])
            bb32 = art_dir / "iso_bb_fp32.onnx"
            bb16 = art_dir / "iso_bb_fp16.onnx"
            hd32 = art_dir / "iso_hd_fp32.onnx"
            hd16 = art_dir / "iso_hd_fp16.onnx"
            torch.onnx.export(extractor, imgs[:1], str(bb32), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
            torch.onnx.export(hw, (dummy_s, imgs[:1]), str(hd32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
            onnx.save(convert_float_to_float16(onnx.load(str(bb32)), keep_io_types=True, op_block_list=["Div"]), str(bb16))
            onnx.save(convert_float_to_float16(onnx.load(str(hd32)), keep_io_types=True, op_block_list=["Div"]), str(hd16))

            for iso_name, bbp, hdp in [
                ("iso_bb16_head32", bb16, hd32),
                ("iso_bb32_head16", bb32, hd16),
            ]:
                s_bb = make_ort_session(bbp, "DmlExecutionProvider")
                s_hd = make_ort_session(hdp, "DmlExecutionProvider")
                b_in, h_in0, h_in1 = s_bb.get_inputs()[0].name, s_hd.get_inputs()[0].name, s_hd.get_inputs()[1].name
                t0 = time.perf_counter()
                outs = []
                for arr in inputs_np:
                    sem = s_bb.run(None, {b_in: arr})[0]
                    outs.append(s_hd.run(None, {h_in0: sem, h_in1: arr})[0])
                ms_img = (time.perf_counter() - t0) * 1000.0 / len(inputs_np)
                entry[iso_name] = eval_arrays(outs, labels, masks, pt_maps_ref, pt_scores_ref, ms_img, get_rss_mb())
                print(
                    f"[ISO   bottle          | {iso_name:18s}] PixAP={entry[iso_name].get('pixel_ap', -1):.4f} "
                    f"AUPRO={entry[iso_name].get('aupro_030', -1):.4f} r_pix={entry[iso_name].get('pixel_pearson_r', -1):.5f}",
                    flush=True,
                )
                del s_bb, s_hd
            for p in [bb32, bb16, hd32, hd16]:
                p.unlink(missing_ok=True)

        for p in [fp32_p, int8_p, fp16_pure_p, fp16_div_p, fp16_mix7_p]:
            p.unlink(missing_ok=True)
        unit_p.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        results[tag] = entry

    return results


def run_efficientad_hardware_benchmark(art_dir: Path, met_dir: Path, force: bool = False) -> dict:
    unit_p = met_dir / "unit_efficientad_hw.json"
    if not force and unit_p.exists():
        print("[RESUME] Skipping efficientad_hw", flush=True)
        return json.loads(unit_p.read_text(encoding="utf-8"))
    model = EfficientADSWrapper(EXP_ROOT / ".cache" / "efficientad" / "teacher_small.pth").eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.student.parameters()) + sum(p.numel() for p in model.ae.parameters())

    torch.set_num_threads(12)
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t0 = time.perf_counter()
        for _ in range(100):
            model(x)
        pt_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    fp32_p = art_dir / "efficientad_s_256_fp32.onnx"
    fp16_pure_p = art_dir / "efficientad_s_256_fp16_pure.onnx"
    fp16_div_p = art_dir / "efficientad_s_256_fp16_div.onnx"
    torch.onnx.export(model, x, str(fp32_p), input_names=["image"], output_names=["amap"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(fp32_p)), keep_io_types=True), str(fp16_pure_p))
    onnx.save(convert_float_to_float16(onnx.load(str(fp32_p)), keep_io_types=True, op_block_list=["Div"]), str(fp16_div_p))

    x_list = [np.random.randn(1, 3, 256, 256).astype(np.float32) for _ in range(100)]
    res = {
        "input_resolution": "256x256",
        "total_params": int(total_params),
        "per_class_adapted_params": int(trainable_params),
        "per_class_state_mb_fp32": float(total_params * 4 / (1024.0 ** 2)),
        "pytorch_cpu_12t": {"mean_ms_per_img": float(pt_ms), "fps": float(1000.0 / pt_ms), "rss_mb": get_rss_mb()},
    }
    for name, path, prov in [
        ("onnx_cpu_fp32", fp32_p, "CPUExecutionProvider"),
        ("onnx_dml_fp32", fp32_p, "DmlExecutionProvider"),
        ("onnx_dml_fp16_pure", fp16_pure_p, "DmlExecutionProvider"),
        ("onnx_dml_fp16_div", fp16_div_p, "DmlExecutionProvider"),
    ]:
        sess = make_ort_session(path, prov)
        outs, ms_img, rss_mb = benchmark_ort_session(sess, x_list, warmup=10)
        stacked = np.concatenate(outs, axis=0)
        finite = bool(np.all(np.isfinite(stacked)))
        res[name] = {"mean_ms_per_img": float(ms_img), "fps": float(1000.0 / ms_img), "rss_mb": float(rss_mb), "all_finite": finite}
        print(f"[EFFICIENTAD-S {name:18s}] ms={ms_img:.2f} fps={1000.0/ms_img:.1f} finite={finite} rss={rss_mb:.1f}MB", flush=True)
        del sess
    for p in [fp32_p, fp16_pure_p, fp16_div_p]:
        p.unlink(missing_ok=True)
    unit_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="555k DirectML audit, PaDiM d=128 fix, and EfficientAD-S hardware benchmark")
    parser.add_argument("--auto-pack", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(6)

    run_dir = EXP_ROOT / "runs" / "exp_15_efficientad_dml_audit"
    art_dir = run_dir / "artifacts"
    met_dir = run_dir / "metrics"
    log_dir = run_dir / "logs"
    for d in [art_dir, met_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.yaml").write_text(yaml.safe_dump({"experiment_name": run_dir.name}, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()

    summary = {
        "component_and_padim_audit": run_padim_and_component_audit(extractor, art_dir, met_dir, force=args.force),
        "efficientad_s_hardware": run_efficientad_hardware_benchmark(art_dir, met_dir, force=args.force),
        "dml_555k_real_datasets": run_dml_555k_audit(extractor, art_dir, met_dir, force=args.force),
    }

    (met_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_15_efficientad_dml_audit\n- Full 555k DML operator audit + PaDiM d=128 exact footprint/timing + EfficientAD-S hardware benchmark.\n", encoding="utf-8")
    (log_dir / "stdout.log").write_text("Completed exp_15.", encoding="utf-8")

    if args.auto_pack:
        pack_experiment(run_dir, note="Full 555k DirectML audit, PaDiM d=128 fix, and EfficientAD-S hardware benchmark")


if __name__ == "__main__":
    main()
