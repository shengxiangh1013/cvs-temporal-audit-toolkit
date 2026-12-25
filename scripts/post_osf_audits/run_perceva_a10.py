#!/usr/bin/env python3
"""A10 runner for the PercEVA-CVS third-party audit (inference only, no training).

Stages
  S1-SAGES : EVA-02-L Stage-1 single-frame logits on the 5,400 locked SAGES-test frames (0.2 fps)
  S1-ENDO  : official feature extraction (feature_extractor/extract_ft.py) on Endoscapes test
  S2-ENDO  : official Stage-2 gated temporal Perceiver (inference_temporal.py, 15-frame 1-fps causal window)
Everything is written under /tmp (the NAS quota was exhausted earlier) and the small result
files are uploaded to houshengxiang/cvs-audit-v2-out -> outputs/third_party_cvs_audit/perceva/.

Deviation (documented in the receipt): a copy of extract_ft.py is used in which
`patch_embeddings` is stored as None and image embeddings are cloned. The Stage-2 model reads
`image_embeddings` only (ft_type=image_embeddings); the patch tensors are views onto a whole
batch storage and would otherwise write ~100 GB of unused data. Embedding values are unchanged.
"""
import os, re, sys, json, time, glob, shutil, zipfile, tarfile, hashlib, pathlib, subprocess, traceback, importlib

REPO = "houshengxiang/cvs-audit-v2-out"
WORK = pathlib.Path("/tmp/perceva_work")
RES = WORK / "results"
for d in (WORK, RES):
    d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", "/tmp")
RECEIPT = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}, "errors": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_token():
    txt = ""
    for p in ["/mnt/workspace/resume_amd192g.sh", "/mnt/workspace/run_amd192g_dinov2_518.py"]:
        if os.path.exists(p):
            txt += open(p, errors="ignore").read() + "\n"
    return re.findall(r"ms-[0-9a-f-]+", txt)[0]


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_deps():
    mods = {
        "transformers": "transformers==5.1.0", "accelerate": "accelerate==1.12.0",
        "torchmetrics": "torchmetrics==1.8.2", "safetensors": "safetensors", "timm": "timm",
        "pandas": "pandas", "sklearn": "scikit-learn", "yaml": "pyyaml", "scipy": "scipy",
        "tqdm": "tqdm", "einops": "einops", "cv2": "opencv-python-headless",
        "matplotlib": "matplotlib", "pycocotools": "pycocotools",
    }
    need = []
    for m, spec in mods.items():
        try:
            importlib.import_module(m)
        except Exception:
            need.append(spec)
    if need:
        log(f"pip install missing: {need}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-i",
                        "https://pypi.tuna.tsinghua.edu.cn/simple", *need], check=False)


def fetch(api_dl, rel, local_dir):
    return api_dl(REPO, file_path=rel, local_dir=str(local_dir))


def main():
    t_all = time.time()
    ensure_deps()
    import numpy as np, pandas as pd, torch
    from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import dataset_file_download
    RECEIPT["torch"] = torch.__version__
    RECEIPT["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    api = HubApi()
    api.login(get_token())

    # ---------------- 1. weights + code ----------------
    wdir = WORK / "dl"
    base = "inputs/third_party_perceva"
    files = [
        "PercEVA-CVS-main.zip",
        "perceva_cvs_weights/sages2024/SHA256SUMS.txt",
        "perceva_cvs_weights/sages2024/eva02_encoder/best_eva02_enc_cvs.pt",
        "perceva_cvs_weights/endoscapes2023/SHA256SUMS.txt",
        "perceva_cvs_weights/endoscapes2023/eva02_encoder/model.safetensors",
        "perceva_cvs_weights/endoscapes2023/perceiver/config.json",
        "perceva_cvs_weights/endoscapes2023/perceiver/best/checkpoint-109/model.safetensors",
    ]
    t0 = time.time()
    for rel in files:
        if not (wdir / base / rel).exists():
            log(f"download {rel}")
            fetch(dataset_file_download, f"{base}/{rel}", wdir)
    log(f"weights/code ready in {time.time()-t0:.1f}s")
    root_w = wdir / base / "perceva_cvs_weights"

    # SHA-256 verification against the authors' manifests
    verify = {}
    for ds in ("sages2024", "endoscapes2023"):
        man = root_w / ds / "SHA256SUMS.txt"
        for line in man.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                h, name = parts[0], parts[-1].lstrip("./*")
                target = (root_w / ds) / name
                if target.exists():
                    ok = sha256(target) == h
                    verify[f"{ds}/{name}"] = ok
                    log(f"sha256 {ds}/{name}: {'OK' if ok else 'MISMATCH'}")
    RECEIPT["sha256_vs_author_manifest"] = verify

    code_root = WORK / "code"
    if not code_root.exists():
        zipfile.ZipFile(wdir / base / "PercEVA-CVS-main.zip").extractall(code_root)
    code = next(code_root.iterdir())
    sys.path.insert(0, str(code))

    # ---------------- 2. data ----------------
    nas = pathlib.Path("/mnt/workspace/third_party_cvs_audit/data")
    endo_root = None
    for cand in (nas / "endoscapes", WORK / "data" / "endoscapes"):
        tdir = cand / "test"
        if (tdir / "annotation_ds_coco.json").exists() and len(list(tdir.glob("*.jpg"))) >= 9747:
            endo_root = cand
            break
    if endo_root is None:
        log("downloading endoscapes.zip (test split only will be extracted)")
        fetch(dataset_file_download, "inputs/post_osf/endoscapes.zip", WORK / "data_dl")
        z = zipfile.ZipFile(WORK / "data_dl" / "inputs/post_osf/endoscapes.zip")
        z.extractall(WORK / "data", members=[m for m in z.namelist() if m.startswith("endoscapes/test/")])
        endo_root = WORK / "data" / "endoscapes"
    n_endo = len(list((endo_root / "test").glob("*.jpg")))
    log(f"Endoscapes root {endo_root}: {n_endo} test jpgs; annotation present={ (endo_root/'test'/'annotation_ds_coco.json').exists() }")

    sages_root = None
    for cand in (nas / "sages_test", WORK / "data" / "sages_test"):
        if cand.exists() and len(list(cand.rglob("*.jpg"))) >= 5400:
            sages_root = cand
            break
    if sages_root is None:
        log("downloading SAGES test frames tar")
        fetch(dataset_file_download, "inputs/post_osf/sages_test_frames_0p2fps.tar", WORK / "data_dl")
        (WORK / "data" / "sages_test").mkdir(parents=True, exist_ok=True)
        tarfile.open(WORK / "data_dl" / "inputs/post_osf/sages_test_frames_0p2fps.tar").extractall(WORK / "data" / "sages_test")
        sages_root = WORK / "data" / "sages_test"
    log(f"SAGES root {sages_root}: {len(list(sages_root.rglob('*.jpg')))} jpgs")
    RECEIPT["counts"] = {"endoscapes_test_jpgs": n_endo, "sages_test_jpgs": len(list(sages_root.rglob('*.jpg')))}

    # ---------------- 3. Stage-1 loader with strict check ----------------
    import timm
    from safetensors.torch import load_file
    MODEL_NAME = "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"

    def load_stage1(path):
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=3)
        if str(path).endswith(".safetensors"):
            sd = load_file(str(path), device="cpu")
        else:
            st = torch.load(str(path), map_location="cpu")
            sd = st["model"] if isinstance(st, dict) and "model" in st else st
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        if any(k.startswith("model.") for k in sd):
            sd = {k.replace("model.", "", 1): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        return model, sd, list(missing), list(unexpected)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- S1-SAGES ----------------
    try:
        t0 = time.time()
        model, sd, miss, unexp = load_stage1(root_w / "sages2024/eva02_encoder/best_eva02_enc_cvs.pt")
        RECEIPT["stages"]["S1_SAGES_load"] = {"missing": len(miss), "unexpected": len(unexp), "missing_head": miss[:5], "unexpected_head": unexp[:5]}
        log(f"S1-SAGES weights loaded: missing={len(miss)} unexpected={len(unexp)}")
        model = model.to(device).eval()
        from torchvision.transforms import Compose, Lambda, Resize, ToTensor, Normalize
        from torch.utils.data import Dataset, DataLoader
        from PIL import Image
        tfm = Compose([Lambda(lambda x: x.convert("RGB")), Resize((448, 448)), ToTensor(),
                       Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        paths = sorted(str(p) for p in sages_root.rglob("*.jpg"))

        class DS(Dataset):
            def __len__(self): return len(paths)
            def __getitem__(self, i): return tfm(Image.open(paths[i])), i

        dl = DataLoader(DS(), batch_size=48, shuffle=False, num_workers=8, pin_memory=True)
        out = np.zeros((len(paths), 3), dtype=np.float32)
        with torch.inference_mode():
            for x, idx in dl:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lg = model(x.to(device, non_blocking=True))
                out[idx.numpy()] = lg.float().cpu().numpy()
        rel = [os.path.relpath(p, sages_root) for p in paths]
        df = pd.DataFrame({"rel_path": rel, "c1_logit": out[:, 0], "c2_logit": out[:, 1], "c3_logit": out[:, 2]})
        df.to_csv(RES / "perceva_stage1_sages_test.csv", index=False)
        RECEIPT["stages"]["S1_SAGES"] = {"rows": len(df), "sec": round(time.time() - t0, 1)}
        log(f"S1-SAGES done: {len(df)} rows in {time.time()-t0:.1f}s")
        del model
        torch.cuda.empty_cache()
    except Exception:
        RECEIPT["errors"]["S1_SAGES"] = traceback.format_exc()
        log("S1-SAGES FAILED\n" + RECEIPT["errors"]["S1_SAGES"])

    # ---------------- S1-ENDO (official extractor, patched copy) ----------------
    try:
        t0 = time.time()
        _m, sd_e, miss_e, unexp_e = load_stage1(root_w / "endoscapes2023/eva02_encoder/model.safetensors")
        RECEIPT["stages"]["S1_ENDO_load"] = {"missing": len(miss_e), "unexpected": len(unexp_e), "missing_head": miss_e[:5], "unexpected_head": unexp_e[:5]}
        log(f"S1-ENDO weights loaded: missing={len(miss_e)} unexpected={len(unexp_e)}")
        head_w = sd_e["head.weight"].float().numpy()
        head_b = sd_e["head.bias"].float().numpy()
        del _m

        src = (code / "feature_extractor" / "extract_ft.py").read_text()
        patched = src.replace('"patch_embeddings":  feats_h[i] if save_patches else None,',
                              '"patch_embeddings":  None,').replace('"image_embeddings":  pre_h[i],', '"image_embeddings":  pre_h[i].clone(),')
        assert patched != src, "extract_ft.py patch did not apply"
        (code / "feature_extractor" / "extract_ft_noPatch.py").write_text(patched)
        RECEIPT["extract_ft_patch"] = "patch_embeddings=None, image_embeddings cloned (values unchanged)"
        feats_root = WORK / "endo_feats"
        cmd = [sys.executable, "feature_extractor/extract_ft_noPatch.py", "--dataset", "endoscapes",
               "--weights_path", str(root_w / "endoscapes2023/eva02_encoder/model.safetensors"),
               "--data_path", str(endo_root), "--splits", "test", "--output_root", str(feats_root),
               "--batch_size", "32", "--num_workers", "8"]
        log("running extract_ft: " + " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(code), capture_output=True, text=True)
        (RES / "extract_ft_stdout.txt").write_text(r.stdout[-20000:] + "\n---STDERR---\n" + r.stderr[-20000:])
        if r.returncode != 0:
            raise RuntimeError("extract_ft failed: " + r.stderr[-3000:])
        fdir = feats_root / "test" / "features"
        rows = []
        for vd in sorted(os.listdir(fdir)):
            for fp in sorted(glob.glob(str(fdir / vd / "frame_*.pth"))):
                p = torch.load(fp, map_location="cpu", weights_only=False)
                e = p["image_embeddings"].float().numpy()
                lg = e @ head_w.T + head_b
                rows.append((str(p["video_name"]), int(p["frame_id"]), float(lg[0]), float(lg[1]), float(lg[2])))
        df = pd.DataFrame(rows, columns=["case_id", "frame_id", "c1_logit", "c2_logit", "c3_logit"])
        df.to_csv(RES / "perceva_stage1_endoscapes_test_all_frames.csv", index=False)
        RECEIPT["stages"]["S1_ENDO"] = {"rows": len(df), "sec": round(time.time() - t0, 1)}
        log(f"S1-ENDO done: {len(df)} frames in {time.time()-t0:.1f}s")
    except Exception:
        RECEIPT["errors"]["S1_ENDO"] = traceback.format_exc()
        log("S1-ENDO FAILED\n" + RECEIPT["errors"]["S1_ENDO"])

    # ---------------- S2-ENDO (official Stage-2 inference) ----------------
    try:
        t0 = time.time()
        wp = WORK / "weights_perceiver_endoscapes"
        if wp.exists():
            shutil.rmtree(wp)
        shutil.copytree(root_w / "endoscapes2023/perceiver", wp)
        cfgp = wp / "config.json"
        cfg = json.loads(cfgp.read_text())
        RECEIPT["perceiver_cfg_keys"] = {k: cfg.get(k) for k in ("window_size", "fps", "temporal_mode", "ft_type", "data_path", "K", "d_model")}
        cfg["data_path"] = str(endo_root)
        cfgp.write_text(json.dumps(cfg, indent=2))
        outd = WORK / "infer_endo_stage2"
        cmd = [sys.executable, "inference_temporal.py", "--model_path", str(wp),
               "--split_path", str(WORK / "endo_feats" / "test"), "--dataset", "endoscapes",
               "--no_bench_latency", "--out_dir", str(outd)]
        log("running inference_temporal: " + " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(code), capture_output=True, text=True)
        (RES / "stage2_stdout.txt").write_text(r.stdout[-30000:] + "\n---STDERR---\n" + r.stderr[-10000:])
        if r.returncode != 0:
            raise RuntimeError("inference_temporal failed: " + r.stderr[-3000:])
        for f in outd.rglob("*"):
            if f.is_file() and (f.suffix == ".json") and f.stat().st_size < 50_000_000:
                shutil.copy2(f, RES / ("stage2_endo_" + f.name))
        ri = json.loads((outd / "run_info.json").read_text())
        RECEIPT["stages"]["S2_ENDO"] = {"sec": round(time.time() - t0, 1), "missing_keys": len(ri.get("missing_keys", [])),
                                        "unexpected_keys": len(ri.get("unexpected_keys", [])), "state_info": ri.get("state_info")}
        log(f"S2-ENDO done in {time.time()-t0:.1f}s; missing={len(ri.get('missing_keys', []))} unexpected={len(ri.get('unexpected_keys', []))}")
    except Exception:
        RECEIPT["errors"]["S2_ENDO"] = traceback.format_exc()
        log("S2-ENDO FAILED\n" + RECEIPT["errors"]["S2_ENDO"])

    # ---------------- upload ----------------
    RECEIPT["total_sec"] = round(time.time() - t_all, 1)
    (RES / "perceva_a10_receipt.json").write_text(json.dumps(RECEIPT, indent=2))
    for f in sorted(RES.iterdir()):
        log(f"result file: {f.name} ({f.stat().st_size/1e3:.1f} KB)")
    api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(RES),
                      path_in_repo="outputs/third_party_cvs_audit/perceva",
                      commit_message="PercEVA-CVS Stage-1/Stage-2 third-party audit predictions")
    log("UPLOADED outputs/third_party_cvs_audit/perceva")
    log("=== PERCEVA_ALL_DONE ===")


if __name__ == "__main__":
    main()
