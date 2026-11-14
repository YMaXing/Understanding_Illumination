#!/usr/bin/env python3
"""Run the Study 1 model-track models on the 25 development images and compute the per-pair cue values
(illumination_edge/study1h_models.py defines the cues; this file computes them from the model outputs).

    cd illumination_edge/models
    uv run python run_models.py tonemap         # outputs/models/srgb8/<stem>.png (the one fixed tone mapping)
    uv run python run_models.py mask2former     # outputs/models/mask2former/
    uv run python run_models.py silt            # outputs/models/silt/
    uv run python run_models.py materialistic   # outputs/models/materialistic/
    uv run python run_models.py all

Inputs: outputs/models/pairs.json (study1h_models.py export). Each model sees the same 8-bit sRGB image (TONEMAP below)
and its own official preprocessing. Third-party code is imported from third_party/ at the pinned commits, unmodified;
two runtime shims replace downloads / uncompiled ops (documented in README.md). Seeds fixed (torch / numpy 0);
inference is deterministic up to cuDNN.
"""

import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TP = HERE / "third_party"
WT = HERE / "weights"
OUT = HERE.parent / "outputs" / "models"
torch.manual_seed(0)
np.random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- the one fixed tone mapping
def tonemap(img16):
    """16-bit linear RGB (H, W, 3) -> 8-bit sRGB, the same rule for every image and model:
    1. x = img / P, P = the 99.5th percentile of all channel values of the image (>= 1), clipped to [0, 1]
       (the project's preview convention, common.tone);
    2. the sRGB transfer function (IEC 61966-2-1): 12.92 x for x <= 0.0031308, else 1.055 x^(1/2.4) - 0.055;
    3. round to uint8. No white balance or colour-space conversion: the TIFF's RGB is treated as linear sRGB primaries."""
    x = img16.astype(np.float32)
    x = np.clip(x / max(float(np.percentile(x, 99.5)), 1.0), 0, 1)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype(np.uint8)


def tonemap_camera(img16):
    """Camera-like variant (owner, 2026-11-13; declared once, not tuned): 16-bit linear RGB -> 8-bit sRGB.
    1. exposure: x = img * 0.18 / median(Y), Y = Rec. 709 luminance (0.2126 R + 0.7152 G + 0.0722 B) over all pixels,
       so the image's median luminance maps to 0.18 (middle grey);
    2. highlight roll-off: the ACES filmic curve fit (Narkowicz 2015), per channel,
       f(x) = x (2.51 x + 0.03) / (x (2.43 x + 0.59) + 0.14), clipped to [0, 1] (0.18 -> 0.267, smooth shoulder to 1);
    3. the sRGB transfer function (IEC 61966-2-1); round to uint8. No white balance (as tonemap)."""
    x = img16.astype(np.float32)
    Y = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    x = x * (0.18 / max(float(np.median(Y)), 1e-6))
    f = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    y = np.where(f <= 0.0031308, 12.92 * f, 1.055 * np.power(f, 1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype(np.uint8)


TONEMAPS = {"std": ("srgb8", tonemap), "camera": ("srgb8_camera", tonemap_camera)}


def load_rgb16(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.dtype != np.uint16:
        raise ValueError(f"{p}: need a 3-channel uint16 TIFF")
    return np.ascontiguousarray(im[..., ::-1])


def inputs():
    P = json.loads((OUT / "pairs.json").read_text())
    by = {}
    for q in P["pairs"]:
        by.setdefault(q["image"], []).append(q)
    return P["images"], by


def srgb(im, tm="std"):
    d, fn = TONEMAPS[tm]
    f = OUT / d / f"{im['stem']}.png"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), fn(load_rgb16(im["path"]))[..., ::-1])
    return cv2.imread(str(f))[..., ::-1].copy()   # RGB uint8


def patch_mean(a, r, c, h):
    H, W = a.shape[:2]
    return a[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].reshape(-1, *a.shape[2:]).mean(0)


def patch_major(a, r, c, h):
    H, W = a.shape[:2]
    v = a[max(r - h, 0):min(r + h + 1, H), max(c - h, 0):min(c + h + 1, W)].ravel()
    return int(np.bincount(v).argmax())


def edge_point(q):
    a, b = np.array(q["a"], float), np.array(q["b"], float)
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    return a + q["edge_pos"] * u


def timed(fn):
    if DEV == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    if DEV == "cuda":
        torch.cuda.synchronize()
    return r, time.perf_counter() - t0


def save(nm, pairs, runtime):
    (OUT / nm).mkdir(parents=True, exist_ok=True)
    (OUT / nm / "pair_cues.json").write_text(json.dumps(dict(pairs=pairs, runtime=runtime), default=float))


# ---------------------------------------------------------------- Mask2Former (Swin-L, Mapillary Vistas semantic)
def run_mask2former(a):
    sys.path.insert(0, str(TP / "Mask2Former"))
    # shim 1: the MultiScaleDeformableAttention CUDA op is not compiled (no nvcc). A stub module lets the import
    # succeed; MSDeformAttn.forward then falls back (its own try / except) to ms_deform_attn_core_pytorch.
    stub = types.ModuleType("MultiScaleDeformableAttention")
    sys.modules["MultiScaleDeformableAttention"] = stub
    # panopticapi is only used by the panoptic training dataset mappers, which inference never calls
    sys.modules.setdefault("panopticapi", types.ModuleType("panopticapi"))
    pu = types.ModuleType("panopticapi.utils")
    pu.rgb2id = None
    sys.modules.setdefault("panopticapi.utils", pu)
    from detectron2.config import get_cfg
    from detectron2.data import MetadataCatalog
    from detectron2.engine import DefaultPredictor
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(TP / "Mask2Former" / "configs" / "mapillary-vistas" / "semantic-segmentation" / "swin" /
                            "maskformer2_swin_large_IN21k_384_bs16_300k.yaml"))
    cfg.MODEL.WEIGHTS = str(WT / "mask2former" / "model_final_90ee2d.pkl")
    cfg.MODEL.DEVICE = DEV
    cfg.freeze()
    names = MetadataCatalog.get(cfg.DATASETS.TEST[0]).stuff_classes
    mark = [i for i, n in enumerate(names) if n.startswith("Lane Marking")]
    print("Mask2Former classes", len(names), "marking:", [names[i] for i in mark], "test size", cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST)
    pred = DefaultPredictor(cfg)          # loads only MODEL.WEIGHTS (Swin backbone built from the config, no hub)
    images, by = inputs()
    res, rts = {}, []
    od = OUT / "mask2former"
    od.mkdir(parents=True, exist_ok=True)
    for im in images:
        rgb = srgb(im)
        bgr = rgb[..., ::-1].copy()   # DefaultPredictor takes BGR (cv2 order) and converts to cfg.INPUT.FORMAT itself
        with torch.no_grad():
            out, dt = timed(lambda: pred(bgr))
        rts.append(dt)
        S = out["sem_seg"].float()
        S = S / S.sum(0, keepdim=True).clamp_min(1e-12)
        lab = S.argmax(0).cpu().numpy().astype(np.uint8)
        pm = S[mark].sum(0).cpu().numpy().astype(np.float32)
        np.savez_compressed(od / f"{im['stem']}.npz", label=lab, marking=pm.astype(np.float16))
        for q in by.get(im["stem"], []):
            ma, mb = patch_mean(pm, *q["a"], q["half"]), patch_mean(pm, *q["b"], q["half_b"])
            la, lb = patch_major(lab, *q["a"], q["half"]), patch_major(lab, *q["b"], q["half_b"])
            res[q["t"]] = dict(m2f_cue=float(abs(ma - mb)), m2f_sep=float((la in mark) != (lb in mark)),
                               m2f_any=float(la != lb), m2f_any_sep=float(la != lb), m2f_label_a=names[la], m2f_label_b=names[lb])
        print("mask2former", im["stem"], f"{dt:.2f}s", flush=True)
    save("mask2former", res, f"{np.median(rts[1:] or rts):.2f} s / image (median; input upscaled to the config's test size)")


# ---------------------------------------------------------------- SILT (PVT v2-B5, SBU)
def run_silt(a):
    sys.path.insert(0, str(TP / "SILT"))
    from omegaconf import OmegaConf
    from torchvision import transforms
    from model.network import Network
    from scipy import ndimage as ndi

    ck = torch.load(WT / "silt" / "silt_pvtv2b5_sbu.ckpt", map_location=DEV, weights_only=False)  # official file (DOWNLOADS.md)
    am = ck["configs"]
    ai = OmegaConf.load(TP / "SILT" / "configs" / "inference_config.yaml")
    net = Network(input_resolution=am["training_config"]["data"]["resolution"], backbone=am["training_config"]["backbone"]).to(DEV)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    R, k, thr = ai["resolution"], ai["crop_size"], ai["threshold_for_result"]
    print("SILT backbone", am["training_config"]["backbone"], "resolution", R, "crop", ai["crop"], k, "threshold", thr)
    images, by = inputs()
    res, rts = {}, []
    tm = getattr(a, "tonemap", "std")
    nm = "silt" if tm == "std" else f"silt_{tm}"
    od = OUT / nm
    od.mkdir(parents=True, exist_ok=True)
    print("SILT tone mapping:", tm, "->", od)

    def infer(x):   # infer.py, crop branch, verbatim logic
        n = k * k
        sep = torch.zeros((n + 1, 3, R, R), device=DEV)
        sep[-1] = x.squeeze(0).clone()
        ln = R // k
        for i in range(k):
            for j in range(k):
                sep[i * k + j] = transforms.Resize(R)(x[:, :, i * ln:(i + 1) * ln, j * ln:(j + 1) * ln].squeeze(0))
        r0 = net(sep)
        g = r0[-1].unsqueeze(0).clone()
        r0 = transforms.Resize(ln)(r0)
        loc = torch.zeros((1, 1, R, R), device=DEV)
        for i in range(k):
            for j in range(k):
                loc[:, :, i * ln:(i + 1) * ln, j * ln:(j + 1) * ln] = r0[i * k + j:i * k + j + 1]
        loc = loc * (g > ai["filter_threshold"])
        return torch.maximum(g, loc)

    from PIL import Image
    tf = transforms.Compose([transforms.Resize([R, R]), transforms.ToTensor()])
    for im in images:
        rgb = srgb(im, tm)
        H, W = rgb.shape[:2]
        x = tf(Image.fromarray(rgb)).unsqueeze(0).to(DEV)
        with torch.no_grad():
            r, dt = timed(lambda: infer(x))
        rts.append(dt)
        prob = transforms.Resize((H, W))(r.squeeze(0))[0].cpu().numpy()          # as infer.py: resize, then threshold
        mask = prob > thr
        bnd = mask & ~ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(2, 1), border_value=1)
        dist = ndi.distance_transform_edt(~bnd) if bnd.any() else np.full((H, W), np.inf)
        np.savez_compressed(od / f"{im['stem']}.npz", prob=prob.astype(np.float16), mask=mask)
        for q in by.get(im["stem"], []):
            ep = edge_point(q)
            r_, c_ = int(round(min(max(ep[0], 0), H - 1))), int(round(min(max(ep[1], 0), W - 1)))
            d = float(min(dist[r_, c_], 50.0))
            sa, sb = patch_mean(mask.astype(np.float32), *q["a"], q["half"]) > 0.5, patch_mean(mask.astype(np.float32), *q["b"], q["half_b"]) > 0.5
            res[q["t"]] = dict(silt_d=d, silt_nobnd=float(d > 3), silt_sep=float(sa != sb),
                               silt_pa=float(patch_mean(prob, *q["a"], q["half"])), silt_pb=float(patch_mean(prob, *q["b"], q["half_b"])))
        print("silt", im["stem"], f"{dt * 1000:.0f} ms", flush=True)
    save(nm, res, f"{1000 * np.median(rts[1:] or rts):.0f} ms / image (median; 512 input + 2 x 2 crops, batch 5)")


# ---------------------------------------------------------------- Materialistic
def run_materialistic(a):
    sys.path.insert(0, str(TP / "materialistic"))
    sys.path.insert(0, str(TP / "dino"))
    import vision_transformer as vits
    from torchvision import transforms
    from PIL import Image

    # shim 2: the repo builds its backbone with torch.hub.load('facebookresearch/dino:main', 'dino_vitb8',
    # pretrained=True), which downloads DINO weights. We build the same architecture from the pinned DINO code
    # with no weights (hubconf: vit_base(patch_size=8, num_classes=0)); every weight then comes from the
    # Materialistic checkpoint, loaded strictly.
    real_hub = torch.hub.load
    torch.hub.load = lambda repo, name, pretrained=True, **kw: vits.vit_base(patch_size=8, num_classes=0) \
        if (repo, name) == ("facebookresearch/dino:main", "dino_vitb8") else real_hub(repo, name, pretrained=pretrained, **kw)
    from src.models.transformer import Transformer
    net = Transformer()
    torch.hub.load = real_hub
    cks = sorted(p for p in (WT / "materialistic").rglob("*.ckpt") if "__MACOSX" not in p.parts)
    print("Materialistic checkpoints found:", [str(c.relative_to(WT)) for c in cks])
    ck = torch.load(cks[0], map_location="cpu", weights_only=False)   # official file (DOWNLOADS.md)
    sd = ck.get("state_dict", ck)
    sd = {k[len("net."):] if k.startswith("net.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=True), None
    print("Materialistic strict load ok; DINO backbone keys from checkpoint:", sum(k.startswith("dino_model.") for k in sd))
    net.to(DEV).eval()
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    images, by = inputs()
    res, rts = {}, []
    for im in images:
        rgb = srgb(im)
        H, W = rgb.shape[:2]
        s = 512 / min(H, W)                                  # demo: shorter side to 512 (BOX), then a 512 x 512 window
        pil = Image.fromarray(rgb).resize((round(W * s), round(H * s)), Image.BOX)
        T = norm(transforms.ToTensor()(pil)).to(DEV)
        h2, w2 = T.shape[1:]
        for q in by.get(im["stem"], []):
            A, B = np.array(q["a"]) * s, np.array(q["b"]) * s
            mid = (A + B) / 2
            r0 = int(np.clip(round(mid[0]) - 256, 0, h2 - 512))
            c0 = int(np.clip(round(mid[1]) - 256, 0, w2 - 512))
            x = T[:, r0:r0 + 512, c0:c0 + 512].unsqueeze(0).repeat(2, 1, 1, 1)
            ra, rb = np.clip(np.round(A - [r0, c0]), 0, 511).astype(int), np.clip(np.round(B - [r0, c0]), 0, 511).astype(int)
            ref = torch.tensor([ra.tolist(), rb.tolist()], device=DEV)
            with torch.no_grad():
                out, dt = timed(lambda: net(x, ref)[0])
            rts.append(dt / 2)
            sc = out.cpu().numpy()
            ha, hb = max(int(round(q["half"] * s)), 1), max(int(round(q["half_b"] * s)), 1)
            s_ab = float(patch_mean(sc[0], *rb.tolist(), hb))   # query at A, score over B
            s_ba = float(patch_mean(sc[1], *ra.tolist(), ha))   # query at B, score over A
            sim = (s_ab + s_ba) / 2
            res[q["t"]] = dict(mat_cue=1 - sim, mat_sep=float(sim < 0.5), mat_ab=s_ab, mat_ba=s_ba)
        print("materialistic", im["stem"], len(by.get(im["stem"], [])), "pairs", flush=True)
    save("materialistic", res, f"{1000 * np.median(rts[2:] or rts):.0f} ms / query (median; 512 x 512 window; 2 queries per pair)")


def build_materialistic():
    """Strict-load check (owner item 4a): returns the net and the missing / unexpected key lists of a non-strict load,
    then re-loads strictly."""
    sys.path.insert(0, str(TP / "materialistic"))
    sys.path.insert(0, str(TP / "dino"))
    import vision_transformer as vits
    real_hub = torch.hub.load
    torch.hub.load = lambda repo, name, pretrained=True, **kw: vits.vit_base(patch_size=8, num_classes=0) \
        if (repo, name) == ("facebookresearch/dino:main", "dino_vitb8") else real_hub(repo, name, pretrained=pretrained, **kw)
    from src.models.transformer import Transformer
    net = Transformer()
    torch.hub.load = real_hub
    init = {k: v.clone() for k, v in net.state_dict().items() if k.startswith("dino_model.")}
    ck = torch.load(WT / "materialistic" / "materialistic_checkpoint" / "model.ckpt", map_location="cpu", weights_only=False)
    sd = {k[len("net."):] if k.startswith("net.") else k: v for k, v in ck["state_dict"].items()}
    r = net.load_state_dict(sd, strict=False)
    net.load_state_dict(sd, strict=True)
    dk = [k for k in sd if k.startswith("dino_model.")]
    changed = sum(not torch.equal(init[k], sd[k]) for k in dk if k in init)
    info = dict(missing=list(r.missing_keys), unexpected=list(r.unexpected_keys), n_checkpoint_keys=len(sd), n_model_keys=len(net.state_dict()),
                dino_keys_in_checkpoint=len(dk), dino_model_keys=len(init), dino_keys_differing_from_random_init=changed,
                checkpoint_top_keys=sorted(ck.keys()))
    return net, info


def mat_context(net, x):
    """Image part of Transformer.forward: DINO + the four spatial transforms (once per window)."""
    act = net.activations
    net.dino_model(x)
    return [net.spatial_transform_1(act["1"]), net.spatial_transform_2(act["2"]), net.spatial_transform_3(act["3"]), net.spatial_transform_4(act["4"])]


def mat_forward_split(net, x, ref, ctx=None, chunk=6):
    """Transformer.forward split into the image part (once per window) and the query part (cross attention + fusion),
    run over the queries in chunks of `chunk` (6 fits the 16 GB GPU; 18 at once spills, 17.1 GB peak). Same modules
    and order as src/models/transformer.py."""
    if ctx is None:
        ctx = mat_context(net, x)
    if ref.shape[0] > chunk:
        return torch.cat([mat_forward_split(net, x, ref[j:j + chunk], ctx, chunk) for j in range(0, ref.shape[0], chunk)])
    B, H, W = ref.shape[0], x.shape[2], x.shape[3]
    outs = []
    for i, (c, sz) in enumerate(zip(ctx, (256, 128, 64, 64))):
        cb = c.expand(B, -1, -1, -1)
        ca = getattr(net, f"cross_attention_{i + 1}")(cb.permute(0, 2, 3, 1).reshape(B, -1, 256), ref)[0]
        outs.append(ca.permute(0, 2, 1).reshape(B, -1, sz, sz))
    p4 = net.fusion_4(outs[3])
    p3 = net.fusion_3(outs[2], p4)
    p2 = net.fusion_2(outs[1], p3)
    p1 = net.fusion_1(outs[0], p2)
    return torch.sigmoid(net.out_conv(p1.permute(0, 2, 3, 1)).reshape(B, H, W))


def run_materialistic2(a):
    """Retest (owner item 4): native-resolution 256 x 256 window centred on the A-B segment midpoint (clamped to the
    image), resized to the 512 x 512 input (bicubic); 3 x 3 query grid per patch (offsets -h, 0, +h); score A->B =
    mean over A's 9 queries of the score averaged over B's patch (half scaled x2), and B->A likewise; s = mean of the
    two. Both tone mappings."""
    from torchvision import transforms
    from PIL import Image
    net, info = build_materialistic()
    print("Materialistic strict check:", {k: (v if not isinstance(v, list) or len(v) < 8 else v[:8]) for k, v in info.items()})
    net.to(DEV).eval()
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    images, by = inputs()
    # equivalence check of the split forward against the repo's forward on one window
    im0 = images[0]
    x0 = norm(transforms.ToTensor()(Image.fromarray(srgb(im0)[:256, :256]).resize((512, 512), Image.BICUBIC))).unsqueeze(0).to(DEV)
    ref0 = torch.tensor([[100, 120], [300, 260]], device=DEV)
    with torch.no_grad():
        o_ref = net(x0.repeat(2, 1, 1, 1), ref0)[0]
        o_split = mat_forward_split(net, x0, ref0)
    info["split_forward_max_abs_diff"] = float((o_ref - o_split).abs().max())
    print("split forward max |diff| vs repo forward:", info["split_forward_max_abs_diff"])
    for tm in a.tonemaps:
        nm = f"materialistic2_{tm}"
        part = OUT / nm / "partial.json"           # resume: results saved after every image
        part.parent.mkdir(parents=True, exist_ok=True)
        P_ = json.loads(part.read_text()) if part.exists() else dict(res={}, rts=[], done=[])
        res, rts = P_["res"], P_["rts"]
        for k_, im in enumerate(images):
            if im["stem"] in P_["done"]:
                continue
            t_im = time.perf_counter()
            rgb = srgb(im, tm)
            H, W = rgb.shape[:2]
            for q in by.get(im["stem"], []):
                A, B = np.array(q["a"], float), np.array(q["b"], float)
                mid = (A + B) / 2
                r0 = int(np.clip(round(mid[0]) - 128, 0, H - 256))
                c0 = int(np.clip(round(mid[1]) - 128, 0, W - 256))
                crop = Image.fromarray(rgb[r0:r0 + 256, c0:c0 + 256]).resize((512, 512), Image.BICUBIC)
                x = norm(transforms.ToTensor()(crop)).unsqueeze(0).to(DEV)
                ga = [(A + [dr, dc] - [r0, c0]) * 2 for dr in (-q["half"], 0, q["half"]) for dc in (-q["half"], 0, q["half"])]
                gb = [(B + [dr, dc] - [r0, c0]) * 2 for dr in (-q["half_b"], 0, q["half_b"]) for dc in (-q["half_b"], 0, q["half_b"])]
                ref = torch.tensor(np.clip(np.round(ga + gb), 0, 511).astype(int), device=DEV)
                with torch.no_grad():
                    sc, dt = timed(lambda: mat_forward_split(net, x, ref))
                rts.append(dt)
                sc = sc.cpu().numpy()
                bc = np.clip(np.round((B - [r0, c0]) * 2), 0, 511).astype(int)
                ac = np.clip(np.round((A - [r0, c0]) * 2), 0, 511).astype(int)
                s_ab = float(np.mean([patch_mean(sc[i], *bc, 2 * q["half_b"]) for i in range(9)]))
                s_ba = float(np.mean([patch_mean(sc[9 + i], *ac, 2 * q["half"]) for i in range(9)]))
                sim = (s_ab + s_ba) / 2
                res[q["t"]] = {f"mat2{tm}_cue": 1 - sim, f"mat2{tm}_sep": float(sim < 0.5), f"mat2{tm}_ab": s_ab, f"mat2{tm}_ba": s_ba}
            P_["done"].append(im["stem"])
            part.write_text(json.dumps(P_))
            print(f"materialistic2 {tm} {k_ + 1}/{len(images)} {im['stem']} {len(by.get(im['stem'], []))} pairs "
                  f"{time.perf_counter() - t_im:.0f} s", flush=True)
        save(nm, res, f"{1000 * np.median(rts[5:] or rts):.0f} ms / pair (median; one 512 x 512 backbone pass + 18 queries)")
        (OUT / nm / "check.json").write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tonemap", "mask2former", "silt", "materialistic", "materialistic2", "all"])
    ap.add_argument("--tonemap", default="std", choices=list(TONEMAPS), help="SILT: which tone mapping")
    ap.add_argument("--tonemaps", nargs="+", default=["std", "camera"], help="materialistic2: tone mappings to run")
    a = ap.parse_args()
    if a.cmd == "materialistic2":
        run_materialistic2(a)
        return
    if a.cmd == "tonemap":
        for im in inputs()[0]:
            srgb(im)
        return
    for nm, fn in (("silt", run_silt), ("materialistic", run_materialistic), ("mask2former", run_mask2former)):
        if a.cmd in (nm, "all"):
            fn(a)


if __name__ == "__main__":
    main()
