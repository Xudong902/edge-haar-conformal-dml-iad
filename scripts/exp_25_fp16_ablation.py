import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers.float16 import convert_float_to_float16

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor
from datasets import InspectionDataset, load_kolektorsdd2, load_mvtec_category
from env_paths import configure_local_caches
from exp_18c_mean_norm_fp16 import FP16SafeHead
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from verify_dml_parity import compute_val_stats_for_head


def make_dml(p: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(p), sess_options=opts, providers=["DmlExecutionProvider"])


def run_pair(s_bb, s_hd, arrs, labels, masks, pt_scores, pt_maps):
    bn = s_bb.get_inputs()[0].name
    h0, h1 = s_hd.get_inputs()[0].name, s_hd.get_inputs()[1].name
    for _ in range(5):
        s_hd.run(None, {h0: s_bb.run(None, {bn: arrs[0]})[0], h1: arrs[0]})
    outs = []
    t0 = time.perf_counter()
    for a in arrs:
        sem = s_bb.run(None, {bn: a})[0]
        outs.append(s_hd.run(None, {h0: sem, h1: a})[0])
    dt = time.perf_counter() - t0
    maps = np.concatenate([o[:, 0, :, :] for o in outs], axis=0)
    n_nf = int(np.sum(~np.isfinite(maps)))
    if n_nf > 0:
        return {"status": "nonfinite", "n_nf": n_nf, "ms": float(dt * 1000 / len(arrs))}
    sc = anomaly_map_to_image_score(torch.from_numpy(maps).unsqueeze(1), top_frac=0.01).numpy()
    met = evaluate_anomaly_predictions(labels, sc, masks, maps)
    return {
        "status": "ok",
        "ms": float(dt * 1000 / len(arrs)),
        "pixel_ap": float(met["pixel_ap"]),
        "aupro_030": float(met["aupro_030"]),
        "r_img": float(np.corrcoef(sc, pt_scores)[0, 1]),
        "r_pix": float(np.corrcoef(maps.reshape(-1), pt_maps.reshape(-1))[0, 1]),
    }


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    out_dir = EXP_ROOT / "runs" / "exp_25_fp16_ablation" / "metrics"
    tmp_dir = EXP_ROOT / "runs" / "exp_25_fp16_ablation" / "tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ext = FrozenDINOv2Extractor(img_size=224, pretrained=True).eval()
    d_img = torch.randn(1, 3, 224, 224)
    d_sem = ext(d_img)
    bb32_p = tmp_dir / "bb32.onnx"
    bb16_div_p = tmp_dir / "bb16_div32.onnx"
    bb16_pure_p = tmp_dir / "bb16_pure.onnx"
    torch.onnx.export(ext, d_img, str(bb32_p), input_names=["image"], output_names=["sem"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(bb32_p)), keep_io_types=True, op_block_list=["Div"]), str(bb16_div_p))
    onnx.save(convert_float_to_float16(onnx.load(str(bb32_p)), keep_io_types=True), str(bb16_pure_p))

    s_bb16_div = make_dml(bb16_div_p)


    sp = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", "bottle", seed=42)
    head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
    head.load_state_dict(torch.load(EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts/bottle_seed42_head.pt", map_location="cpu"))
    vs = compute_val_stats_for_head(head, ext, sp["val"])
    ds = InspectionDataset(sp["test"], img_size=224)
    imgs = torch.stack([ds[i]["image"] for i in range(len(ds))], dim=0)
    labels = np.array([ds[i]["label"] for i in range(len(ds))], dtype=np.int64)
    masks = np.stack([ds[i]["mask"].numpy() for i in range(len(ds))], axis=0)
    arrs = [imgs[i : i + 1].numpy().astype(np.float32) for i in range(len(ds))]
    with torch.no_grad():
        pt_maps = np.concatenate([smooth_anomaly_map(head(ext(imgs[i : i + 1]), img=imgs[i : i + 1], val_stats=vs)["amap"], 224, 4.0).squeeze(1).numpy() for i in range(len(ds))], axis=0)
    pt_sc = anomaly_map_to_image_score(torch.from_numpy(pt_maps).unsqueeze(1), top_frac=0.01).numpy()

    bottle_2x2 = {}
    for name, use_scaling, eps in [
        ("orig_noKN_eps1e-12", False, 1e-12),
        ("eps_only_noKN_eps1e-4", False, 1e-4),
        ("KN_only_eps1e-12", True, 1e-12),
        ("both_KN_eps1e-4", True, 1e-4),
    ]:
        sh = FP16SafeHead(head, val_stats=vs, use_scaling=use_scaling, eps=eps).eval()
        h32 = tmp_dir / f"hd32_{name}.onnx"
        h16 = tmp_dir / f"hd16_{name}.onnx"
        torch.onnx.export(sh, (d_sem, d_img), str(h32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
        onnx.save(convert_float_to_float16(onnx.load(str(h32)), keep_io_types=True, op_block_list=[]), str(h16))
        s_hd = make_dml(h16)
        r = run_pair(s_bb16_div, s_hd, arrs, labels, masks, pt_sc, pt_maps)
        bottle_2x2[name] = r
        print(f"[BOTTLE 2x2] {name:24s} -> {r}", flush=True)
        del s_hd
        h32.unlink(missing_ok=True); h16.unlink(missing_ok=True)


    spk = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=42, strict_count_check=True)
    hk = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
    hk.load_state_dict(torch.load(EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/artifacts/kolektorsdd2_seed42_head.pt", map_location="cpu"))
    dsk = InspectionDataset(spk["test"], img_size=224)
    k_imgs = torch.stack([dsk[i]["image"] for i in range(len(dsk))], dim=0)
    k_y = np.array([dsk[i]["label"] for i in range(len(dsk))], dtype=np.int64)
    k_m = np.stack([dsk[i]["mask"].numpy() for i in range(len(dsk))], axis=0)
    k_arrs = [k_imgs[i : i + 1].numpy().astype(np.float32) for i in range(len(dsk))]
    with torch.no_grad():
        k_pt_maps = np.concatenate([smooth_anomaly_map(hk(ext(k_imgs[i : i + 1]), img=k_imgs[i : i + 1])["amap"], 224, 4.0).squeeze(1).numpy() for i in range(0, len(dsk))], axis=0)
    k_pt_sc = anomaly_map_to_image_score(torch.from_numpy(k_pt_maps).unsqueeze(1), top_frac=0.01).numpy()
    k_pt_ref = evaluate_anomaly_predictions(k_y, k_pt_sc, k_m, k_pt_maps)

    shk = FP16SafeHead(hk, val_stats=None, use_scaling=True, eps=1e-4).eval()
    hk32 = tmp_dir / "hk32.onnx"; hk16 = tmp_dir / "hk16.onnx"
    torch.onnx.export(shk, (d_sem, d_img), str(hk32), input_names=["sem", "image"], output_names=["amap"], opset_version=17, dynamo=False)
    onnx.save(convert_float_to_float16(onnx.load(str(hk32)), keep_io_types=True, op_block_list=[]), str(hk16))
    s_hk16 = make_dml(hk16)
    s_bb32 = make_dml(bb32_p)
    s_bb16_pure = make_dml(bb16_pure_p)

    ksdd_check = {"pt_fp32_pixel_ap": float(k_pt_ref["pixel_ap"]), "pt_fp32_aupro": float(k_pt_ref["aupro_030"])}
    for bname, s_bb in [("BB32_HD16safe", s_bb32), ("BB16div32_HD16safe", s_bb16_div), ("BB16pure_HD16safe", s_bb16_pure)]:
        r = run_pair(s_bb, s_hk16, k_arrs, k_y, k_m, k_pt_sc, k_pt_maps)
        ksdd_check[bname] = r
        print(f"[KSDD2 BB] {bname:22s} -> {r}", flush=True)

    del s_bb32, s_bb16_div, s_bb16_pure, s_hk16
    for p in tmp_dir.glob("*"):
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()

    res = {"bottle_2x2": bottle_2x2, "ksdd2_bb_check": ksdd_check}
    (out_dir / "fp16_ablation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved fp16_ablation.json")


if __name__ == "__main__":
    main()
