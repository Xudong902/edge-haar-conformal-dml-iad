import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.transformers.float16 import convert_float_to_float16

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))
sys.path.insert(0, str(EXP_ROOT / ".cache" / "efficientad"))

from backbone import FrozenDINOv2Extractor
from common import get_autoencoder, get_pdn_small
from datasets import InspectionDataset, load_mvtec_category
from env_paths import configure_local_caches
from exp_18c_mean_norm_fp16 import FP16SafeHead
from model import WaveletReconHead
from verify_dml_parity import ExportableFullDetector, compute_val_stats_for_head


def make_session(p: Path, provider: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), sess_options=opts, providers=[provider])


def summarize_times(ms_list: list[float]) -> dict:
    a = np.asarray(ms_list, dtype=np.float64)
    q25, q50, q75, p95, p99 = np.percentile(a, [25, 50, 75, 95, 99])
    return {
        "n_timed": int(a.size),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std(ddof=1)),
        "median_ms": float(q50),
        "iqr_ms": float(q75 - q25),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "fps_from_mean": float(1000.0 / a.mean()),
    }


def time_single_session(sess: ort.InferenceSession, arrs: list[np.ndarray], warmup: int = 10, repeats: int = 3) -> dict:
    inp = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {inp: arrs[0]})
    times = []
    for _ in range(repeats):
        for a in arrs:
            t0 = time.perf_counter()
            sess.run(None, {inp: a})
            times.append((time.perf_counter() - t0) * 1000.0)
    return summarize_times(times)


def time_split_session(s_bb: ort.InferenceSession, s_hd: ort.InferenceSession, arrs: list[np.ndarray], warmup: int = 10, repeats: int = 3) -> dict:
    bn = s_bb.get_inputs()[0].name
    h0, h1 = s_hd.get_inputs()[0].name, s_hd.get_inputs()[1].name
    for _ in range(warmup):
        sem = s_bb.run(None, {bn: arrs[0]})[0]
        s_hd.run(None, {h0: sem, h1: arrs[0]})
    times = []
    for _ in range(repeats):
        for a in arrs:
            t0 = time.perf_counter()
            sem = s_bb.run(None, {bn: a})[0]
            s_hd.run(None, {h0: sem, h1: a})
            times.append((time.perf_counter() - t0) * 1000.0)
    return summarize_times(times)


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
        map_comb = F.pad(0.5 * map_st + 0.5 * map_ae, (4, 4, 4, 4))
        return F.interpolate(map_comb, size=(256, 256), mode="bilinear", align_corners=False)


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    out_dir = EXP_ROOT / "runs" / "exp_21_latency_variance" / "metrics"
    tmp_dir = EXP_ROOT / "runs" / "exp_21_latency_variance" / "tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", "bottle", seed=42)
    ds224 = InspectionDataset(sp["test"], img_size=224)
    arrs224 = [ds224[i]["image"].unsqueeze(0).numpy().astype(np.float32) for i in range(len(ds224))]
    ds256 = InspectionDataset(sp["test"], img_size=256)
    arrs256 = [ds256[i]["image"].unsqueeze(0).numpy().astype(np.float32) for i in range(len(ds256))]

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()
    head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
    head.load_state_dict(torch.load(EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt", map_location="cpu"))
    vs = compute_val_stats_for_head(head, extractor, sp["val"])

    full_det = ExportableFullDetector(extractor, head, val_stats=vs).eval()
    safe_h = FP16SafeHead(head, val_stats=vs, use_scaling=True, eps=1e-4).eval()
    d_img = torch.randn(1, 3, 224, 224)
    d_sem = extractor(d_img)

    full32_p = tmp_dir / "full32.onnx"
    bb32_p = tmp_dir / "bb32.onnx"
    bb16_p = tmp_dir / "bb16_divsafe.onnx"
    hd32_p = tmp_dir / "hd32.onnx"
    hd16_p = tmp_dir / "hd16_safe.onnx"
    eff32_p = tmp_dir / "eff32.onnx"
    eff16_p = tmp_dir / "eff16.onnx"

    torch.onnx.export(full_det, d_img, str(full32_p), input_names=["image"], output_names=["amap"], opset_version=17, dynamo=False)
    torch.onnx.export(extractor, d_img, str(bb32_p), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(bb32_p)), keep_io_types=True, op_block_list=["Div"]), str(bb16_p))
    torch.onnx.export(safe_h, (d_sem, d_img), str(hd32_p), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(hd32_p)), keep_io_types=True, op_block_list=[]), str(hd16_p))

    eff = EfficientADSWrapper(EXP_ROOT / ".cache" / "efficientad" / "teacher_small.pth").eval()
    torch.onnx.export(eff, torch.randn(1, 3, 256, 256), str(eff32_p), input_names=["image"], output_names=["amap"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(eff32_p)), keep_io_types=True), str(eff16_p))

    results = {"protocol": "MVTec Bottle (n=83) x 3 passes = 249 timed images, batch=1, warmup=10, time.perf_counter()"}

    s_full_cpu = make_session(full32_p, "CPUExecutionProvider")
    results["ours_onnx_cpu_fp32_224"] = time_single_session(s_full_cpu, arrs224, warmup=10, repeats=1)
    print("ours_onnx_cpu_fp32_224:", results["ours_onnx_cpu_fp32_224"], flush=True)
    del s_full_cpu

    s_full_dml = make_session(full32_p, "DmlExecutionProvider")
    results["ours_dml_fp32_224"] = time_single_session(s_full_dml, arrs224, warmup=10, repeats=3)
    print("ours_dml_fp32_224:", results["ours_dml_fp32_224"], flush=True)
    del s_full_dml

    s_bb16 = make_session(bb16_p, "DmlExecutionProvider")
    s_hd32 = make_session(hd32_p, "DmlExecutionProvider")
    results["ours_dml_bb16_hd32_224"] = time_split_session(s_bb16, s_hd32, arrs224, warmup=10, repeats=3)
    print("ours_dml_bb16_hd32_224:", results["ours_dml_bb16_hd32_224"], flush=True)
    del s_hd32

    s_hd16 = make_session(hd16_p, "DmlExecutionProvider")
    results["ours_dml_1overN_fp16_224"] = time_split_session(s_bb16, s_hd16, arrs224, warmup=10, repeats=3)
    print("ours_dml_1overN_fp16_224:", results["ours_dml_1overN_fp16_224"], flush=True)
    del s_bb16, s_hd16

    s_eff_dml32 = make_session(eff32_p, "DmlExecutionProvider")
    results["effad_dml_fp32_256"] = time_single_session(s_eff_dml32, arrs256, warmup=10, repeats=3)
    print("effad_dml_fp32_256:", results["effad_dml_fp32_256"], flush=True)
    del s_eff_dml32

    s_eff_dml16 = make_session(eff16_p, "DmlExecutionProvider")
    results["effad_dml_fp16_256"] = time_single_session(s_eff_dml16, arrs256, warmup=10, repeats=3)
    print("effad_dml_fp16_256:", results["effad_dml_fp16_256"], flush=True)
    del s_eff_dml16

    for p in tmp_dir.glob("*"):
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()

    out_p = out_dir / "latency_variance.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
