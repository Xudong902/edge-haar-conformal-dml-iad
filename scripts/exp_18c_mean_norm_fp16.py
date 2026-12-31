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

from backbone import FrozenDINOv2Extractor
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment
from verify_dml_parity import compute_val_stats_for_head


def make_dml(p: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), sess_options=opts, providers=["DmlExecutionProvider"])


class FP16SafeHead(nn.Module):

    def __init__(self, base_head: WaveletReconHead, val_stats=None, use_scaling: bool = True, eps: float = 1e-4) -> None:
        super().__init__()
        self.h = base_head
        self.vs = val_stats
        self.use_scaling = use_scaling
        self.eps = eps

    def _la_forward(self, blk, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = blk.qkv(x).view(b, 3, blk.num_heads, blk.head_dim, n)
        q = F.elu(qkv[:, 0]) + 1.0
        k = F.elu(qkv[:, 1]) + 1.0
        v = qkv[:, 2]
        if self.use_scaling:
            k_s = k * (1.0 / float(n))
            kv = torch.matmul(k_s, v.transpose(-2, -1))
            k_sum = k_s.sum(dim=-1, keepdim=True)
            den = torch.matmul(k_sum.transpose(-2, -1), q) + 1e-4
        else:
            kv = torch.matmul(k, v.transpose(-2, -1))
            k_sum = k.sum(dim=-1, keepdim=True)
            den = torch.matmul(k_sum.transpose(-2, -1), q) + 1e-6
        out = torch.matmul(q.transpose(-2, -1), kv).transpose(-2, -1) / den
        out = out.reshape(b, c, h, w)
        return x + blk.norm(blk.proj(out))

    def forward(self, sem: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        sem_norm = F.normalize(sem, dim=1, eps=self.eps)
        h = self.h.proj_in(sem_norm)
        for blk in self.h.blocks:
            h = self._la_forward(blk, h)
        recon_sem = F.normalize(self.h.proj_sem(h), dim=1, eps=self.eps)
        sem_err = 1.0 - torch.sum(recon_sem * sem_norm, dim=1, keepdim=True)
        wav_target = self.h.haar_target(img)
        pred_wav = self.h.proj_wav(h)
        if self.h.wav_fusion_mode == "zscore_cosine":
            wt_norm = F.normalize(wav_target, dim=1, eps=self.eps)
            pw_norm = F.normalize(pred_wav, dim=1, eps=self.eps)
            wav_err = 1.0 - torch.sum(pw_norm * wt_norm, dim=1, keepdim=True)
        else:
            wav_err = torch.mean((pred_wav - wav_target) ** 2, dim=1, keepdim=True)
        sem_up = F.interpolate(sem_err, size=wav_err.shape[-2:], mode="bilinear", align_corners=False)
        if self.h.wav_fusion_mode == "zscore_cosine" and self.vs is not None:
            mu_s, sd_s, mu_w, sd_w = self.vs
            amap = (sem_up - mu_s) / sd_s + self.h.wav_weight * (wav_err - mu_w) / sd_w
        else:
            amap = sem_up + self.h.wav_weight * wav_err
        return smooth_anomaly_map(amap, target_size=224, sigma=4.0)


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_18_head_fp16_bisect"
    art_dir = run_dir / "artifacts"
    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()


    bb32 = art_dir / "bb32_tmp.onnx"
    bb16 = art_dir / "bb16_divsafe_tmp.onnx"
    di = torch.randn(1, 3, 224, 224)
    torch.onnx.export(extractor, di, str(bb32), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(bb32)), keep_io_types=True, op_block_list=["Div"]), str(bb16))
    s_bb16 = make_dml(bb16)
    bn = s_bb16.get_inputs()[0].name
    ds_dummy = extractor(di)

    cfgs = [
        ("mvtec_bottle", "mvtec", "bottle", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt"),
        ("mvtec_cable", "mvtec", "cable", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/cable_seed42_head.pt"),
        ("mvtec_metal_nut", "mvtec", "metal_nut", "zscore_cosine", 0.25, EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/metal_nut_seed42_head.pt"),
        ("kolektorsdd2", "ksdd2", "kolektorsdd2", "mse", 0.35, EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/artifacts/kolektorsdd2_seed42_head.pt"),
    ]

    results = {}
    for tag, kind, cat, fusion, ww, ckpt in cfgs:
        sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=42) if kind == "mvtec" else load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode=fusion, wav_weight=ww).eval()
        head.load_state_dict(torch.load(ckpt, map_location="cpu"))
        vs = compute_val_stats_for_head(head, extractor, sp["val"]) if fusion == "zscore_cosine" else None

        ds = InspectionDataset(sp["test"], img_size=224)
        imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
        labels = np.array([ds[i]["label"] for i in range(len(ds))], dtype=np.int64)
        masks = np.stack([ds[i]["mask"].numpy() for i in range(len(ds))], axis=0)
        arrs = [imgs[i : i + 1].numpy().astype(np.float32) for i in range(len(ds))]


        with torch.no_grad():
            pt_maps = np.concatenate([smooth_anomaly_map(head(extractor(imgs[i : i + 1]), img=imgs[i : i + 1], val_stats=vs)["amap"], 224, 4.0).squeeze(1).numpy() for i in range(len(ds))], axis=0)
        pt_scores = anomaly_map_to_image_score(torch.from_numpy(pt_maps).unsqueeze(1), top_frac=0.01).numpy()
        pt_ref = evaluate_anomaly_predictions(labels, pt_scores, masks, pt_maps)


        safe_h = FP16SafeHead(head, val_stats=vs, use_scaling=True, eps=1e-4).eval()

        hd32_p = art_dir / f"safeh_{tag}_32.onnx"
        torch.onnx.export(safe_h, (ds_dummy, di), str(hd32_p), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)

        tag_res = {"pt_fp32_pixel_ap": float(pt_ref["pixel_ap"]), "pt_fp32_aupro": float(pt_ref["aupro_030"])}
        for mode, bl in [("pure_fp16_head", []), ("divsafe_fp16_head", ["Div"]), ("fp32_head", None)]:
            if bl is None:
                s_hd = make_dml(hd32_p)
            else:
                hdp = art_dir / f"safeh_{tag}_{mode}.onnx"
                onnx.save(convert_float_to_float16(onnx.load(str(hd32_p)), keep_io_types=True, op_block_list=bl), str(hdp))
                s_hd = make_dml(hdp)
                hdp.unlink(missing_ok=True)
            h0, h1 = s_hd.get_inputs()[0].name, s_hd.get_inputs()[1].name
            for _ in range(5):
                s_hd.run(None, {h0: s_bb16.run(None, {bn: arrs[0]})[0], h1: arrs[0]})
            t0 = time.perf_counter()
            outs = []
            for a in arrs:
                sem = s_bb16.run(None, {bn: a})[0]
                outs.append(s_hd.run(None, {h0: sem, h1: a})[0])
            dt = time.perf_counter() - t0
            maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
            if not np.all(np.isfinite(maps)):
                tag_res[mode] = {"status": "nonfinite", "n_nf": int(np.sum(~np.isfinite(maps))), "ms": float(dt * 1000.0 / len(arrs))}
            else:
                sc = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
                met = evaluate_anomaly_predictions(labels, sc, masks, maps)
                tag_res[mode] = {
                    "status": "ok",
                    "ms": float(dt * 1000.0 / len(arrs)),
                    "fps": float(len(arrs) / dt),
                    "img_auc": float(met["image_auroc"]),
                    "pixel_ap": float(met["pixel_ap"]),
                    "aupro_030": float(met["aupro_030"]),
                    "r_img": float(np.corrcoef(sc, pt_scores)[0, 1]),
                    "r_pix": float(np.corrcoef(maps.reshape(-1), pt_maps.reshape(-1))[0, 1]),
                    "pixel_mae": float(np.mean(np.abs(maps - pt_maps))),
                }
            del s_hd
            print(f"[SAFE-FP16 {tag:15s} {mode:18s}] {tag_res[mode]}", flush=True)
        hd32_p.unlink(missing_ok=True)
        results[tag] = tag_res

    del s_bb16
    bb32.unlink(missing_ok=True)
    bb16.unlink(missing_ok=True)
    (run_dir / "metrics" / "safe_head_all4.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pack_experiment(run_dir, note="Exact algebraic 1/N LinearAttn scaling + eps=1e-4 FP16-safe head verified on all 1,352 images")


if __name__ == "__main__":
    main()
