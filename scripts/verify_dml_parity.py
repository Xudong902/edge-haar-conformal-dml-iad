import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment


class ExportableFullDetector(nn.Module):

    def __init__(self, extractor: FrozenDINOv2Extractor, head: WaveletReconHead, val_stats=None) -> None:
        super().__init__()
        self.extractor = extractor
        self.head = head
        self.val_stats = val_stats

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        sem = self.extractor(img)
        out = self.head(sem, img=img, val_stats=self.val_stats)
        amap = smooth_anomaly_map(out["amap"], target_size=224, sigma=4.0)
        return amap


def compute_val_stats_for_head(head: WaveletReconHead, extractor: FrozenDINOv2Extractor, records: list) -> tuple[float, float, float, float]:
    ds = InspectionDataset(records, img_size=224)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    sems, wavs = [], []
    with torch.no_grad():
        for b in dl:
            s = extractor(b["image"])
            vo = head(s, img=b["image"])
            v_sem = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            sems.append(v_sem)
            wavs.append(vo["wav_err"])
    all_s = torch.cat(sems, dim=0)
    all_w = torch.cat(wavs, dim=0)
    return (
        float(all_s.mean().item()),
        float(all_s.std().clamp_min(1e-6).item()),
        float(all_w.mean().item()),
        float(all_w.std().clamp_min(1e-6).item()),
    )


def eval_parity_on_dataset(
    tag: str,
    records: list,
    head_ckpt: Path,
    wav_fusion_mode: str,
    wav_weight: float,
    extractor: FrozenDINOv2Extractor,
    art_dir: Path,
    val_records: list | None = None,
) -> dict:
    head = WaveletReconHead(
        sem_dim=extractor.embed_dim,
        wav_dim=18,
        hidden_dim=192,
        bottleneck_type="linear_attn",
        use_wavelet=True,
        wav_fusion_mode=wav_fusion_mode,
        wav_weight=wav_weight,
    )
    head.load_state_dict(torch.load(head_ckpt, map_location="cpu"))
    head.eval()

    val_stats = None
    if wav_fusion_mode == "zscore_cosine" and val_records is not None:
        val_stats = compute_val_stats_for_head(head, extractor, val_records)

    full_model = ExportableFullDetector(extractor, head, val_stats=val_stats).eval()

    ds = InspectionDataset(records, img_size=224)
    imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
    labels = np.array([ds[i]["label"] for i in range(len(ds))], dtype=np.int64)
    masks = np.stack([ds[i]["mask"].numpy() for i in range(len(ds))], axis=0)


    t0 = time.perf_counter()
    pt_maps_list = []
    with torch.no_grad():
        for i in range(imgs.shape[0]):
            pt_maps_list.append(full_model(imgs[i : i + 1]).squeeze(1).numpy())
    pt_dt = time.perf_counter() - t0
    pt_maps = np.concatenate(pt_maps_list, axis=0)
    pt_scores = anomaly_map_to_image_score(torch.from_numpy(pt_maps).unsqueeze(1), top_frac=0.01).numpy()
    pt_metrics = evaluate_anomaly_predictions(labels, pt_scores, masks, pt_maps)
    pt_metrics["mean_ms_per_img"] = float(pt_dt * 1000.0 / imgs.shape[0])


    fp32_path = art_dir / f"parity_{tag}_fp32.onnx"
    fp16_pure_path = art_dir / f"parity_{tag}_fp16_pure.onnx"
    fp16_mixed_path = art_dir / f"parity_{tag}_fp16_mixed.onnx"
    torch.onnx.export(
        full_model,
        imgs[:1],
        str(fp32_path),
        input_names=["image"],
        output_names=["anomaly_map"],
        opset_version=17,
        dynamo=False,
    )
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m_fp32 = onnx.load(str(fp32_path))
    m_fp16_pure = convert_float_to_float16(m_fp32, keep_io_types=True)
    onnx.save(m_fp16_pure, str(fp16_pure_path))


    m_fp16_mixed = convert_float_to_float16(
        onnx.load(str(fp32_path)),
        min_positive_val=1e-4,
        max_finite_val=1e4,
        keep_io_types=True,
        op_block_list=["LayerNormalization", "ReduceMean", "Pow", "Sqrt", "Div", "InstanceNormalization", "Softmax"],
    )
    onnx.save(m_fp16_mixed, str(fp16_mixed_path))

    res = {"n_test": int(imgs.shape[0]), "pytorch_cpu_fp32": pt_metrics}

    for prec_name, onnx_p in [
        ("dml_fp32", fp32_path),
        ("dml_fp16_pure", fp16_pure_path),
        ("dml_fp16_mixed", fp16_mixed_path),
    ]:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["DmlExecutionProvider"])
        inp = sess.get_inputs()[0].name

        sess.run(None, {inp: imgs[:1].numpy().astype(np.float32)})
        t_start = time.perf_counter()
        ort_maps_list = []
        for i in range(imgs.shape[0]):
            out = sess.run(None, {inp: imgs[i : i + 1].numpy().astype(np.float32)})[0]
            ort_maps_list.append(out[:, 0, :, :])
        dt = time.perf_counter() - t_start
        ort_maps = np.concatenate(ort_maps_list, axis=0)
        if not np.all(np.isfinite(ort_maps)):
            n_nonfinite = int(np.sum(~np.isfinite(ort_maps)))
            res[prec_name] = {
                "status": "nonfinite_output",
                "nonfinite_elements": n_nonfinite,
                "total_elements": int(ort_maps.size),
                "mean_ms_per_img": float(dt * 1000.0 / imgs.shape[0]),
            }
            print(
                f"[PARITY {tag} | {prec_name}] NONFINITE ({n_nonfinite}/{ort_maps.size} elements) "
                f"ms/img={res[prec_name]['mean_ms_per_img']:.2f}",
                flush=True,
            )
            continue
        ort_scores = anomaly_map_to_image_score(torch.from_numpy(ort_maps).unsqueeze(1), top_frac=0.01).numpy()
        met = evaluate_anomaly_predictions(labels, ort_scores, masks, ort_maps)
        met["status"] = "ok"
        met["mean_ms_per_img"] = float(dt * 1000.0 / imgs.shape[0])
        met["fps"] = float(imgs.shape[0] / dt)
        met["score_max_abs_diff"] = float(np.max(np.abs(ort_scores - pt_scores)))
        met["score_pearson_r"] = float(np.corrcoef(ort_scores, pt_scores)[0, 1])
        res[prec_name] = met
        print(
            f"[PARITY {tag} | {prec_name}] ImgAUC={met['image_auroc']:.4f} (PT={pt_metrics['image_auroc']:.4f}) "
            f"PixAP={met['pixel_ap']:.4f} r={met['score_pearson_r']:.6f} ms/img={met['mean_ms_per_img']:.2f}",
            flush=True,
        )


    fp32_path.unlink(missing_ok=True)
    fp16_pure_path.unlink(missing_ok=True)
    fp16_mixed_path.unlink(missing_ok=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PyTorch vs ONNX DirectML FP16 test accuracy parity")
    parser.add_argument("--auto-pack", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(4)

    run_dir = EXP_ROOT / "runs" / "exp_10_dml_parity"
    art_dir = run_dir / "artifacts"
    met_dir = run_dir / "metrics"
    log_dir = run_dir / "logs"
    for d in [art_dir, met_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.yaml").write_text(yaml.safe_dump({"experiment_name": run_dir.name}, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True)
    summary = {}


    for cat in ["bottle", "metal_nut", "cable"]:
        ckpt = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts" / f"{cat}_seed42_head.pt"
        if ckpt.exists():
            sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42)
            summary[f"mvtec_{cat}"] = eval_parity_on_dataset(
                f"mvtec_{cat}",
                sp["test"],
                ckpt,
                wav_fusion_mode="zscore_cosine",
                wav_weight=0.25,
                extractor=extractor,
                art_dir=art_dir,
                val_records=sp["val"],
            )


    ks_ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"
    if ks_ckpt.exists():
        sp_ks = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
        summary["kolektorsdd2"] = eval_parity_on_dataset(
            "kolektorsdd2",
            sp_ks["test"],
            ks_ckpt,
            wav_fusion_mode="mse",
            wav_weight=0.35,
            extractor=extractor,
            art_dir=art_dir,
        )

    (met_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_10_dml_parity\n- PyTorch FP32 vs Radeon 760M DirectML FP32/FP16 accuracy & latency parity.\n", encoding="utf-8")
    (log_dir / "train_stdout.log").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.auto_pack:
        pack_experiment(run_dir, note="PyTorch FP32 vs Radeon 760M DirectML FP16 test-set accuracy parity")


if __name__ == "__main__":
    main()
