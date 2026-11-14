# Model-track licences (read before downloading; recorded 2026-11-13)

**Accepted by the owner for this feasibility study only: internal research use, no redistribution** (owner,
2026-11-13). Weights are never committed. Nothing here grants use beyond the feasibility study.

| component | what was read | licence | notes |
|---|---|---|---|
| Mask2Former code (facebookresearch/Mask2Former @ 9b0651c) | `LICENSE`, README "License" | **MIT** (Copyright (c) 2022 Meta). Portions: Swin-Transformer-Semantic-Segmentation MIT; Deformable-DETR ops Apache-2.0 | The README's MIT statement covers the project; the model-zoo weights carry no separate licence. |
| Mask2Former weights `model_final_90ee2d.pkl` (Swin-L IN21k, Mapillary Vistas semantic) | MODEL_ZOO.md | covered by the repo (MIT); **training data Mapillary Vistas: CC BY-NC-SA 4.0** (research edition) | The non-commercial share-alike data licence may bind derivatives; internal research only. |
| detectron2 (facebookresearch/detectron2 @ 247691a) | `LICENSE` | **Apache-2.0** | Built without CUDA ops (no nvcc); the model runs on GPU with pure-PyTorch ops. |
| SILT code + PVT v2-B5 SBU weights (hanyangclarence/SILT @ c888520; moved from Cralence/SILT) | whole repo tree, README | **no licence file** (none in the tree, README or project links) | **Unlicensed: all rights reserved by default.** The owner accepted it for internal feasibility only (2026-11-13). Not usable beyond feasibility without the authors' permission. The backbone file `convnext.py` is Meta-copyright (MIT upstream). Training data SBU (research use). |
| Materialistic code + checkpoint (prafull7/materialistic @ bc2a444; MIT CSAIL + Adobe Research) | whole repo tree, README, project page | **no licence file** | **Unlicensed: all rights reserved by default.** Same owner acceptance and same restriction as SILT. |
| DINO code (facebookresearch/dino @ 7c446df), used only to build Materialistic's ViT-B/8 backbone | `LICENSE` | **Apache-2.0** | **No DINO weights are downloaded.** The backbone is built with pretrained=False and its weights come from the Materialistic checkpoint (strict load). This replaces the repo's `torch.hub.load(..., pretrained=True)`. |
| SDDNet (rmcong/SDDNet_ACMMM23 @ dddcdd4), pre-approved fallback only | whole repo tree, README | **no licence file** | Unlicensed, as above. The code is cloned; the weights are downloaded only if SILT fails. |
