# Cleanup log

Repository cleanup, Phase 1 Part B (2026-12-16). Every deletion is listed with its path, apparent size and how to
regenerate it. Paths are relative to `<Project>` = the folder holding the `codebase*` worktrees, `pipeline_study/` and
`report_assets/`.

Each path was checked before deletion:
- not protected (Phase 0 list);
- not cited in DECISIONS.md, METRICS.md, methods_optimum.md, the report sources, or the pipeline_study/report_assets
  READMEs;
- not read by codebase-3layer;
- not exposed by a symlink in a worktree that is being kept.

Exceptions approved by the owner: the Sobel bundles despite links from codebase-pipeline and codebase-reflection, and
the temp file in image_data/val_set. Where a folder was cited, the cited files and the small text records (.json, .md,
.csv, .txt, .log, .yaml) were kept and only the arrays were deleted.

Pre-cleanup branch tips are kept as local tags `archive/<branch>`; `archive/prep-8d-first` is also on origin.

| batch | path | size | regenerate with |
|---|---|---|---|
| 1 | codebase/.git/objects/44/tmp_obj_xXrsuS | 404KB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/a1/tmp_obj_sFFIT9 | 196KB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/a3/tmp_obj_1oE1sr | 324MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/a3/tmp_obj_mWRk0m | 259MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/e7/tmp_obj_MKB9wf | 215MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/pack/tmp_pack_fJXGbd | 123MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/pack/tmp_pack_GC7w3S | 113MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/.git/objects/pack/tmp_pack_kbQA1D | 493MB | not needed: temp files of interrupted git operations (2026-10-29, 2026-12-11) |
| 1 | codebase/illumination_edge/models/weights/materialistic/checkpoints.zip | 463MB | unzip of the original download (illumination_edge/models/fetch.py, DOWNLOADS.md); every member is byte-identical (CRC, size) to the extracted files kept beside it |
| 1 | codebase/geometry/baseline/baseline_output_batch2 | 54MB | geometry/baseline CLI (python -m illum_baseline infer) on the early batch-2 images; geometry/baseline is frozen |
| 1 | codebase/image_data/val_set/.acharya_mrudula_088.tif.fH6RdK | 4.7MB | not needed: an interrupted-copy temp file, byte-identical to image_data/val_set/acharya_mrudula_088.tif (owner-approved) |
| 1 | codebase/point-annotator/.pytest_cache | 11KB | rebuilt automatically by Python / pytest |
| 1 | codebase/point-annotator/__pycache__ | 86KB | rebuilt automatically by Python / pytest |
| 1 | codebase/training/.pytest_cache | 12KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edges/.pytest_cache | 3.3KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edges/__pycache__ | 66KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/__pycache__ | 373KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edge_pipeline/edge_pipeline/__pycache__ | 435KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edge_pipeline/tools/__pycache__ | 224KB | rebuilt automatically by Python / pytest |
| 1 | codebase/training/tests/__pycache__ | 15KB | rebuilt automatically by Python / pytest |
| 1 | codebase/training/tools/__pycache__ | 367KB | rebuilt automatically by Python / pytest |
| 1 | codebase/training/training/__pycache__ | 8.4KB | rebuilt automatically by Python / pytest |
| 1 | codebase/point-annotator/tests/__pycache__ | 406KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edges/eval/__pycache__ | 56KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edges/prototype_ref/__pycache__ | 6.9KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edges/tests/__pycache__ | 152KB | rebuilt automatically by Python / pytest |
| 1 | codebase/edge_pipeline/edge_pipeline/resolvers/__pycache__ | 9.5KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/baseline/.pytest_cache | 3.9KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/dedicated/.pytest_cache | 17KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/dperp/__pycache__ | 3.5KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/baseline/illum_baseline/__pycache__ | 245KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/baseline/scripts/__pycache__ | 18KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/baseline/tests/__pycache__ | 191KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/dedicated/illum_baseline/__pycache__ | 356KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/dedicated/scripts/__pycache__ | 428KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/dedicated/tests/__pycache__ | 929KB | rebuilt automatically by Python / pytest |
| 1 | codebase/geometry/dedicated/illum_baseline/geom/__pycache__ | 288KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/models/third_party/SDDNet_ACMMM23/__pycache__ | 1.3KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/models/third_party/SDDNet_ACMMM23/datasets/__pycache__ | 24KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/models/third_party/SDDNet_ACMMM23/networks/__pycache__ | 191KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/models/third_party/SDDNet_ACMMM23/resnext/__pycache__ | 39KB | rebuilt automatically by Python / pytest |
| 1 | codebase/illumination_edge/models/third_party/SDDNet_ACMMM23/utils/__pycache__ | 27KB | rebuilt automatically by Python / pytest |
| 1 | codebase/Miniconda3-latest-Linux-x86_64.sh (and untracked on training) | 76MB | re-download the Miniconda installer (also in git history and on archive/training) |
| 1 | codebase-consolidated/Miniconda3-latest-Linux-x86_64.sh | 76MB | re-download the Miniconda installer (untracked here; also in git history) |
| 3 | pipeline_study/bundles/a_cfg3.g_depthfold.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 587MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_depthfold.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 589MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_depthfold.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 586MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_depth.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 581MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_depth.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 583MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_depth.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 581MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_full.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 619MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_full.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 621MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_full.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 619MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_none.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 574MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/a_cfg3.g_none.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 576MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depthfold.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 585MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depthfold.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 587MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depthfold.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 585MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depth.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 579MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depth.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 581MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_depth.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 579MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_full.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 619MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_full.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 621MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_full.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 618MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_none.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 572MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/b_disc_cand.g_none.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 574MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depthfold.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 688MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depthfold.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 690MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depthfold.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 687MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depth.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 686MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depth.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 688MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_depth.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 686MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_full.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 708MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_full.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 710MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_full.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 707MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_none.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 685MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_disc_conf.g_none.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 687MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_fcomb_q02.g_none.r_frozen (arrays: 100 .npz/.tiff; every .json and .log kept) | 837MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_fcomb_q05.g_none.r_frozen (arrays: 100 .npz/.tiff; every .json and .log kept) | 827MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_fuse_q05.g_none.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 662MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/c_fuse_q10.g_none.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 651MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_depthfold.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 972MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_depthfold.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 974MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_depthfold.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 972MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_depth.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 976MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_depth.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 979MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_full.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 973MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_full.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 975MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_full.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 973MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_split_cand_far0.15 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_split_cand_far0.20 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_split_frozen_far0.15 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_split_frozen_far0.20 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v1_cand_c0.08_a50 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v1_cand_c0.10_a200 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_cap14 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_cap35 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_lift0.1 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_lift0.2 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2b_cand_c0.15_a200_g0.7 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_cand_c0.10_a200_g0.7 (arrays: 60 .npz/.tiff; every .json and .log kept) | 732MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_cap14 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_cap35 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_lift0.1 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_lift0.2 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v3_frozen_tier2_c0.06_a200 (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/d_soft_conf.g_none.r_v4_frozen (arrays: 60 .npz/.tiff; every .json and .log kept) | 731MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depthfold.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 807MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depthfold.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 810MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depthfold.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 807MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depth.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 808MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depth.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 810MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_depth.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 807MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_full.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 823MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_full.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 825MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_full.r_frozen (arrays: 80 .npz/.tiff; every .json and .log kept) | 823MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_none.r_cand (arrays: 80 .npz/.tiff; every .json and .log kept) | 805MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_sobel_cont.g_none.r_candlink (arrays: 80 .npz/.tiff; every .json and .log kept) | 807MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_step_r03_k08.g_none.r_frozen (arrays: 12 .npz/.tiff; every .json and .log kept) | 119MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_step_r03_k16.g_none.r_frozen (arrays: 12 .npz/.tiff; every .json and .log kept) | 116MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/bundles/e_step_r05_k16.g_none.r_frozen (arrays: 12 .npz/.tiff; every .json and .log kept) | 110MB | edge_pipeline/run.sh tools/pipeline_bundles.py build --set all80 --arms <arm> --geoms <g> --regs <r> (consolidated; ~1-3 CPU-h per bundle id for 80 images) |
| 3 | pipeline_study/runs/c_disc_conf.g_none.r_frozen.l_hessian.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 287MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_disc_conf.g_none.r_frozen.l_laplacian (arrays: 36 .npz/.tiff; every .json and .log kept) | 287MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_disc_conf.g_none.r_frozen.l_laplacian.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 288MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_disc_conf.g_none.r_frozen.l_mix (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_disc_conf.g_none.r_frozen.l_mix.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q02.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q02.g_none.r_frozen.cap40k (arrays: 24 .npz/.tiff; every .json and .log kept) | 177MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q02_step.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q02_step.g_none.r_frozen.cap40k (arrays: 20 .npz/.tiff; every .json and .log kept) | 149MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q05.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q05.g_none.r_frozen.cap40k (arrays: 24 .npz/.tiff; every .json and .log kept) | 177MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q05_step.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fcomb_q05_step.g_none.r_frozen.cap40k (arrays: 20 .npz/.tiff; every .json and .log kept) | 149MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fuse_q02_step.g_none.r_frozen.cap40k (arrays: 20 .npz/.tiff; every .json and .log kept) | 149MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fuse_q05.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fuse_q05.g_none.r_frozen.cap40k (arrays: 24 .npz/.tiff; every .json and .log kept) | 177MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fuse_q10.g_none.r_frozen (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_fuse_q10.g_none.r_frozen.cap40k (arrays: 24 .npz/.tiff; every .json and .log kept) | 177MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/c_lvl.g_none.r_frozen.cap40k (arrays: 16 .npz/.tiff; every .json and .log kept) | 110MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_ceil_a470.g_none.r_frozen.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 28MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_cont_L20.g_none.r_frozen.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 28MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_lvl_g.g_none.r_frozen.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 28MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_lvl_h.g_none.r_frozen.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 28MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_ratio_lo08.g_none.r_frozen.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 28MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depthfold.r_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depthfold.r_frozen.l_mix (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depthfold.r_frozen.l_mix.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depth.r_cand (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depth.r_candlink (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depth.r_frozen.l_mix (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_depth.r_frozen.l_mix.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_full.r_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_full.r_frozen.l_mix (arrays: 36 .npz/.tiff; every .json and .log kept) | 281MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_full.r_frozen.l_mix.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 283MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.cap40k (arrays: 8 .npz/.tiff; every .json and .log kept) | 56MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_liftfc_l1e-2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_liftfc_l1e-2.cap40k (arrays: 12 .npz/.tiff; every .json and .log kept) | 88MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_liftfc_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_liftfc_l3e-4 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_lift_l1e-2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_lift_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_lift_l3e-4 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_cand.sl_v2b_sym_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_hessian (arrays: 36 .npz/.tiff; every .json and .log kept) | 287MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_hessian.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 287MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.1_l0.3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.1_l1 (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.1_l3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.2_l0.3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.2_l1 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.lit_p95_m0.2_l3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_laplacian (arrays: 36 .npz/.tiff; every .json and .log kept) | 287MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_laplacian.stopG (arrays: 36 .npz/.tiff; every .json and .log kept) | 288MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_mix.stopG (arrays: 240 .npz/.tiff; every .json and .log kept) | 2.0GB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.l_mix.stopG.overcap240k (arrays: 3 .npz/.tiff; every .json and .log kept) | 23MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_liftfc_l1e-2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_liftfc_l1e-2.cap40k (arrays: 12 .npz/.tiff; every .json and .log kept) | 86MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_liftfc_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_liftfc_l1e-3.cap40k (arrays: 4 .npz/.tiff; every .json and .log kept) | 29MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_liftfc_l3e-4 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_lift_l1e-2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_lift_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_lift_l3e-4 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_frozen.sl_v2f_sym_l1e-3 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_split_cand_far0.15 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_split_cand_far0.20 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_split_frozen_far0.15 (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_split_frozen_far0.20 (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v1_cand_c0.08_a50 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v1_cand_c0.10_a200 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_lift0.1 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7_lift0.2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2b_cand_c0.15_a200_g0.7 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2_cand_c0.10_a200_g0.7 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7 (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_lift0.1 (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v2_frozen_c0.10_a200_g0.7_lift0.2 (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v3_frozen_tier2_c0.06_a200 (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/d_soft_conf.g_none.r_v4_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 278MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_cand.g_none.r_frozen.cap40k (arrays: 16 .npz/.tiff; every .json and .log kept) | 110MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_conf.g_none.r_frozen.cap40k (arrays: 16 .npz/.tiff; every .json and .log kept) | 110MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_step_r03_k08.g_none.r_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 279MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_step_r03_k16.g_none.r_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_step_r05_k08.g_none.r_frozen.cap40k (arrays: 16 .npz/.tiff; every .json and .log kept) | 110MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | pipeline_study/runs/e_step_r05_k16.g_none.r_frozen (arrays: 36 .npz/.tiff; every .json and .log kept) | 280MB | training/run.sh tools/pipeline_study.py run --arm <arm>.json --imageset all80 [--cap C] after rebuilding the bundle (GPU; ~15-25 min per 80-image arm at the 20k cap, ~2x at 40k); _optimum.json kept |
| 3 | report_assets/retinex/runs/retinex_classic_t0.0025 (arrays: 80 .npz/.tiff; .json kept) | 924MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_classic_t0.01 (arrays: 80 .npz/.tiff; .json kept) | 1.2GB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_classic_t0.02 (arrays: 80 .npz/.tiff; .json kept) | 1.2GB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_classic_t0.04 (arrays: 80 .npz/.tiff; .json kept) | 1.3GB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.025_r0.0025 (arrays: 80 .npz/.tiff; .json kept) | 829MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.025_r0.005 (arrays: 80 .npz/.tiff; .json kept) | 838MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.025_r0.01 (arrays: 80 .npz/.tiff; .json kept) | 843MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.025_r0.02 (arrays: 80 .npz/.tiff; .json kept) | 847MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.05_r0.0025 (arrays: 80 .npz/.tiff; .json kept) | 838MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.05_r0.01 (arrays: 80 .npz/.tiff; .json kept) | 852MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.1_r0.0025 (arrays: 80 .npz/.tiff; .json kept) | 844MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.1_r0.005 (arrays: 80 .npz/.tiff; .json kept) | 854MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.1_r0.01 (arrays: 80 .npz/.tiff; .json kept) | 862MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.1_r0.02 (arrays: 80 .npz/.tiff; .json kept) | 868MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.2_r0.0025 (arrays: 80 .npz/.tiff; .json kept) | 849MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.2_r0.005 (arrays: 80 .npz/.tiff; .json kept) | 860MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/retinex/runs/retinex_colour_y0.2_r0.01 (arrays: 80 .npz/.tiff; .json kept) | 870MB | illumination_edge/report_assets/retinex_rebuild.py on consolidated (report_assets/README.md Part J; the whole 25-setting build took 23 min wall, ~1-2 s per image per setting); eval/all80 results kept |
| 3 | report_assets/review/material_term/solves (arrays: 252 .npz/.tiff; .json kept) | 1.9GB | illumination_edge/report_assets/mt_solve.py (A3) and the A4 part-2 job files (job.json kept per image; GPU, ~2 min per solve); _optimum.json kept |
| 4 | codebase/training/outputs/phase7c (arrays: 108 files; every .json/.log/.png/.parquet kept; cited arrays kept under a1_illum_only.json, a1_wd.json, a2_bundle.json, a2_img.json, a2_lp.json, a3/gate_run.json, a4.json, grade_b2.json, grade_b2_eta0.json, ncand/manifest.json, oracle.json, solve/b2) | 554MB | training/run.sh tools/phase7c_*.py (phase7c_a4.py, phase7c_grade.py; DECISIONS Phase 7c); GPU solves, ~1 h |
| 4 | codebase/training/outputs/phase7d (arrays: 54 files; every .json/.log/.png/.parquet kept; cited arrays kept under addendum.json, agree.json, ref_rows.json, region_status.json, representability.json, runs/s0.25, stage1.json) | 139MB | training/run.sh tools/phase7d_sweep.py (DECISIONS Phase 7d); GPU, a few hours at 40k |
| 4 | codebase/training/outputs/phase7e (arrays: 229 files; every .json/.log/.png/.parquet kept) | 999MB | training/run.sh tools/phase7e_runs.py (DECISIONS Phase 7e); GPU, ~1-2 h |
| 4 | codebase/training/outputs/phase7f (arrays: 1358 files; every .json/.log/.png/.parquet kept) | 6.9GB | training/run.sh tools/phase7f_runs.py (DECISIONS Phase 7f); GPU, several hours |
| 4 | codebase/training/outputs/phase7g (arrays: 240 files; every .json/.log/.png/.parquet kept) | 1.1GB | edge_pipeline/run.sh tools/phase7g_bundles.py + training/run.sh tools/phase7g_grade.py; CPU bundles + GPU solves, ~2 h |
| 4 | codebase/training/outputs/oracle_headroom (arrays: 480 files; every .json/.log/.png/.parquet kept; cited arrays kept under arms_sam_smoke.json, coverage_snapshot.json, parta.json, rows/snapshot.json, rows/snapshot_60.json, runs/lg_tJ, sam_eval_lg_tJ_60.json, sam_eval_sam_notb_60.json, sam_eval_soft_b50_60.json, sam_eval_soft_bstar_60.json, severe_lg/ctx.json, severe_lg/sheets) | 2.6GB | edge_pipeline/run.sh tools/oracle_headroom.py + its solves (DECISIONS 2026-12-01/02 detection headroom oracle); CPU + GPU, ~2-3 h |
| 4 | codebase/training/outputs/phase7m/L (arrays: 560 files; every .json/.log/.png/.parquet kept; cited arrays kept under runs/soft_score_merger_b4_g0.5) | 3.1GB | training/run.sh tools/phase7m_L.py (Part L); GPU, ~2 h |
| 4 | codebase/training/outputs/phase7m/L2 (arrays: 640 files; every .json/.log/.png/.parquet kept) | 3.2GB | training/run.sh tools/phase7m_L2.py on the phase7m_l2 bundles (Part L2); GPU, ~2 h |
| 4 | codebase/training/outputs/phase7m/part0 (arrays: 22 files; every .json/.log/.png/.parquet kept) | 161MB | training/run.sh tools/phase7m_unet.py / phase7m_review.py (Part 0, U-Net look); GPU |
| 4 | codebase/training/outputs/phase7m/M/batch (arrays: 320 files; every .json/.log/.png/.parquet kept) | 1.5GB | training/run.sh tools/phase7m_M.py batch --config base (base-config batch solves); GPU, ~30 min for 80 |
| 4 | codebase/training/outputs/phase7m/M/batch_cfg3_B (arrays: 240 files; every .json/.log/.png/.parquet kept) | 2.0GB | training/run.sh tools/phase7m_M.py determinism (second solve-only run B on the batch_cfg3 bundles); GPU, ~30 min; determinism_cfg3.json kept |
| 4 | codebase/training/outputs/phase7m/M/det_A_x (arrays: 80 files; every .json/.log/.png/.parquet kept) | 453MB | training/run.sh tools/phase7m_M.py detcache (detector cache check); CPU, minutes |
| 4 | codebase/training/outputs/phase7m/M/det_B_x (arrays: 80 files; every .json/.log/.png/.parquet kept) | 453MB | training/run.sh tools/phase7m_M.py detcache (detector cache check); CPU, minutes |
| 4 | codebase/training/outputs/phase7m/M/e2e (arrays: 75 files; every .json/.log/.png/.parquet kept) | 533MB | edge_pipeline/run.sh tools/e2e_optimum.py IMAGE --out WORKDIR --config base (per image, ~5-14 min) |
| 5 | codebase/geometry/baseline/.venv | 7.3GB | cd geometry/baseline && uv sync (pyproject.toml and uv.lock tracked on consolidated); ~5-15 min, mostly the torch/CUDA wheels |
| 6 | branch prep-8a (tip f3c006a) | 0 B on disk (ref only) | git branch prep-8a archive/prep-8a (commits in consolidated) |
| 6 | branch prep-8b (tip bd6e5ed) | 0 B on disk (ref only) | git branch prep-8b archive/prep-8b (commits in consolidated) |
| 6 | branch prep-8c (tip 1123200) | 0 B on disk (ref only) | git branch prep-8c archive/prep-8c (commits in consolidated) |
| 6 | branch prep-8d (tip 0758ed6) | 0 B on disk (ref only) | git branch prep-8d archive/prep-8d (commits in consolidated) |
| 6 | branch prep-8e (tip 945f59c) | 0 B on disk (ref only) | git branch prep-8e archive/prep-8e (commits in consolidated) |
| 6 | branch prep-8f (tip fe63286) | 0 B on disk (ref only) | git branch prep-8f archive/prep-8f (commits in consolidated) |
| 6 | branch prep-8g (tip 8cf9bf1) | 0 B on disk (ref only) | git branch prep-8g archive/prep-8g (commits in consolidated) |
| 6 | branch prep-8h (tip 0b9eb54) | 0 B on disk (ref only) | git branch prep-8h archive/prep-8h (commits in consolidated) |
| 6 | branch prep-8i (tip 36d545d) | 0 B on disk (ref only) | git branch prep-8i archive/prep-8i (commits in consolidated) |
| 6 | branch prep-8j (tip d66d4e5) | 0 B on disk (ref only) | git branch prep-8j archive/prep-8j (commits in consolidated) |
| 6 | branch prep-8k (tip ad8ab14) | 0 B on disk (ref only) | git branch prep-8k archive/prep-8k (commits in consolidated) |
| 6 | branch prep-8l (tip ae59a4b) | 0 B on disk (ref only) | git branch prep-8l archive/prep-8l (commits in consolidated) |
| 6 | branch prep-8m (tip dfe4fa6) | 0 B on disk (ref only) | git branch prep-8m archive/prep-8m (commits in consolidated) |
| 6 | branch prep-8n (tip b2f4c28) | 0 B on disk (ref only) | git branch prep-8n archive/prep-8n (commits in consolidated) |
| 6 | branch prep-8o (tip 1ea45ac) | 0 B on disk (ref only) | git branch prep-8o archive/prep-8o (commits in consolidated) |
| 6 | branch prep-8p (tip 90f87ad) | 0 B on disk (ref only) | git branch prep-8p archive/prep-8p (commits in consolidated) |
| 6 | branch prep-8r (tip 0f55e27) | 0 B on disk (ref only) | git branch prep-8r archive/prep-8r (commits in consolidated) |
| 6 | branch edge-pipeline (tip 8996486) | 0 B on disk (ref only) | git branch edge-pipeline archive/edge-pipeline (commits in consolidated) |
| 6 | branch study1 (tip e98699b) | 0 B on disk (ref only) | git branch study1 archive/study1 (commits in consolidated) |
| 6 | branch proposal/geom_v1_default (tip ff6f443) | 0 B on disk (ref only) | git branch proposal/geom_v1_default archive/proposal/geom_v1_default (commits in consolidated) |
| 6 | branch proposal/geom_v1_1_default (tip 900766d) | 0 B on disk (ref only) | git branch proposal/geom_v1_1_default archive/proposal/geom_v1_1_default (commits in consolidated) |
| 6 | branch yx_dev (tip cbf79d1) | 0 B on disk (ref only) | git branch yx_dev archive/yx_dev (commits in consolidated) |
| 6 | branch main (tip 2f5a4ef) | 0 B on disk (ref only) | git branch main archive/main (commits in consolidated) |
| 6 | branch metric-pair-annotation (tip 3974a10) | 0 B on disk (ref only) | git branch metric-pair-annotation archive/metric-pair-annotation (commits in consolidated) |
| 6 | ref refs/agents/f80c0571-ac60-4195-b338-7704ef36fbef/checkpoints/turn/0 (commit 8bd8a72, agent-host checkpoint 2026-10-29) | ref only | not needed; its only unique large blobs: vit_12_linear.pth (identical to log_chromaticity/model/vit_12_linear.pth on disk) and log_chromaticity.zip (extracted to <Project>/cleanup_holding/, SHA-256 48087f74...) |
| 6 | ref refs/agents/f80c0571-ac60-4195-b338-7704ef36fbef/checkpoints/turn/1 (commit aa70bac, agent-host checkpoint 2026-10-29) | ref only | not needed; its only unique large blobs: vit_12_linear.pth (identical to log_chromaticity/model/vit_12_linear.pth on disk) and log_chromaticity.zip (extracted to <Project>/cleanup_holding/, SHA-256 48087f74...) |
| 7 | worktree codebase-softlink (branch soft-link; its results lit_penalty/ and soft_link/ moved to codebase/training/outputs/) | 177MB | git worktree add ../codebase-softlink archive/soft-link (code); symlinks as before |
| 7 | branch soft-link (tip bb0a536) | ref only | git branch soft-link archive/soft-link (commits in consolidated) |
| 7 | codebase-prep-l2/edge_pipeline/outputs/phase7m_l2 (Part L2 bundles: 800 .npz; every .json/.log moved to codebase/edge_pipeline/outputs/phase7m_l2/) | 5.6GB | edge_pipeline/run.sh tools/phase7m_l2_bundles.py (branch archive/prep-7m-l2, in consolidated); CPU, ~1-2 h for 8 arms x 80 |
| 7 | worktree codebase-prep-l2 (branch prep-7m-l2; checked-out code and symlinks) | 176MB | git worktree add ../codebase-prep-l2 archive/prep-7m-l2 |
| 7 | branch prep-7m-l2 (tip d79961a) | ref only | git branch prep-7m-l2 archive/prep-7m-l2 (commits in consolidated) |
| 7 | worktree codebase-cpusolve (branch cpu-solve; its results committed on consolidated c7d95b4, 4da4c10) | 224MB | git worktree add ../codebase-cpusolve archive/cpu-solve |
| 7 | branch cpu-solve (tip b51721e) | ref only | git branch cpu-solve archive/cpu-solve (commits in consolidated) |
| 7 | worktree codebase-prep-8r (branch prep-8s; its 2 uncommitted files committed as b774428; outputs phase8r/ and phase8s/ moved to codebase-prep-8a/edge_pipeline/outputs/) | 176MB | git worktree add ../codebase-prep-8r archive/prep-8s |
| 7 | branch prep-8s (tip b774428) | ref only | git branch prep-8s archive/prep-8s (local tag; b774428 is not in consolidated) |

## Space freed

| batch | content | freed |
|---|---|---|
| 1 | stale items, git temp files, caches, the Miniconda installer copies | 2.31 GB |
| 2 | Sobel bundles, deleted after a passing regeneration test (see below) | 59.98 GB |
| 3 | pipeline_study / report_assets arrays of uncited bundles and runs | 108.75 GB |
| 4 | arrays of earlier training outputs (phase7c–7j, oracle_headroom, phase7m arms) | 24.97 GB |
| 5 | geometry/baseline/.venv | 7.82 GB |
| 6 | git: 24 branches, 2 agent-checkpoint refs, gc (.git 4.0 GB → 212 MB) | 3.98 GB |
| 7 | worktrees codebase-softlink, codebase-prep-l2 (incl. its L2 bundles), codebase-cpusolve, codebase-prep-8r | 6.79 GB |
| | **total** | **214.59 GB** |

## Sobel bundles (batch 2): regeneration test, then deleted

Owner rulings, 2026-12-16:
- accept broken links in codebase-pipeline and codebase-reflection;
- then also accept links from codebase-confsub, -contour, -contour-d and -linking;
- delete only after a one-image regeneration test passes.

All the links target folders. Only the `.npz` bundle files were deleted; the folders, every
.json/.yaml/.log/.md/.png, every symlink, and the cited sobel_base k9/taiwei_cui_{070,075,084}.npz were kept. All 155
links into codebase-sobel still resolve.

**Generating code.** Each folder was built by one commit on sobel-base, and each commit is on origin (in
`origin/consolidated`); no archive tag was needed. Each tool file is identical on consolidated. The test ran at
sobel-base tip 1f7c5c2.

| folder (codebase-sobel/edge_pipeline/outputs/) | commit | .npz deleted | size | regenerate with (sobel-base 1f7c5c2, from codebase-sobel) |
|---|---|---|---|---|
| region_sweep (incl. depth bundles written there by region_variants `depth --det frozen` and combined_region `build`) | 0301d86 (+ eb18ba5 region_variants, 7976088 combined_region) | 3,067 | 22.83 GB | `edge_pipeline/run.sh tools/region_sweep.py run --phi P` for P in 1.5 2.0 2.5 3.0 3.43; then `region_variants.py depth --det frozen`; then `combined_region.py build` |
| region_variants | eb18ba5 | 1,600 | 12.01 GB | `edge_pipeline/run.sh tools/region_variants.py chain --cid tol2_cap`, `chain --cid finetau3`, `depth --det tol2_cap`, `depth --det finetau3` (after region_sweep) |
| fold_regions | aad7c0b | 1,600 | 12.04 GB | `edge_pipeline/run.sh tools/fold_regions.py build` (all 20 arms; after combined_region) |
| sobel_base | 18a5fdd | 237 (3 cited kept) | 6.38 GB | `illumination_edge/run.sh sobel_base_run.py build` |
| ceiling2_regions | 1f7c5c2 | 480 | 3.61 GB | `edge_pipeline/run.sh tools/ceiling2_regions.py build` (after combined_region) |
| ceiling_regions | d460002 | 240 | 1.81 GB | `edge_pipeline/run.sh tools/ceiling_regions.py build` (after combined_region) |
| isd_oracle | 7b03324 | 224 | 1.30 GB | `edge_pipeline/run.sh tools/isd_oracle_regions.py chain --v global` and `--v local` (after region_sweep φ 3.43) |

**Regeneration test (2026-12-16).** Image baskar_akilan_051 (train; α 2.10 < 4.7, so the φ 1.5 depth path ran; in
both isd_oracle selections). All 17 build steps above ran with the tools' own functions, with only the job list
restricted to that image. They ran in a scratch worktree at 1f7c5c2 whose seven output folders started empty, with
the same input links as codebase-sobel. Result: every one of the image's bundle files has arrays **bit-identical** to
the original, in all seven folders:

| folder | files compared |
|---|---|
| region_sweep | 39 |
| fold_regions | 20 |
| region_variants | 20 |
| isd_oracle | 14 |
| ceiling2_regions | 6 |
| ceiling_regions | 3 |
| sobel_base | 3 |

None was missing or extra. (Bundle JSONs carry work-folder paths in their provenance, as DECISIONS 2026-12-03
records for the per-image runner.)

**Runtime.** One image, all 17 steps: 13.7 min wall, 18.7 CPU-min (user + sys, incl. workers).
- Full regeneration, upper bound: 21.7 CPU-h (each step's CPU × its image count: 80, or 27 for combined_region, or 16
  for each isd_oracle chain). This counts ~15 s of process start-up once per step per image.
- Without that start-up: ~16 CPU-h. The earlier estimate of 13 CPU-h was low.
- Wall-clock: the original builds' own timing.json files sum to 1.5 h at 8–16 workers, plus a few minutes for the
  depth, combined_region and sobel_base steps; about 2 h at 12 workers.

**Inputs the commands read (keep these for regeneration).**
- **Main checkout:**
  - training/outputs/phase7m/M/e2e_cfg3/<stem>/ (images, isd, det/step_raw, probe, geom, export);
  - edge_pipeline/outputs/phase8f (score model, score-cache manifest, 160 per-image caches) and phase8d_rev/rho;
  - image_data/;
  - the step-6 input targets: edge_pipeline/outputs/fresh38/{isd,geom}, illumination_edge/outputs/{glossy_dev, heldout,
    glossy_confirm_run}/{isd,geom}, log_chromaticity/data/batch1/output, geometry/dedicated/baseline_output/stage_b;
  - the metrics, log_chromaticity and edges environments.
- **codebase-cbase:** illumination_edge/outputs/cbase_p1/step6/ (frozen_gates.json, the job list of every tool; and
  inputs/{img,isd,geom}, links to the main-checkout paths above).
- **codebase-sobel:** illumination_edge/outputs/{shadow_isd, fold_sign, ceiling, ceiling2, isd_oracle/isd,
  sobel_base/parity/tifffile_hashes.json}, about 0.5 GB.
- **Tracked, on origin:** the tools, illumination_edge/detector_configs/{cone_phi*, variants, isd_oracle},
  edge_pipeline/configs/phase8f/C, illumination_edge/frozen, edges/sobel_base.py.

The continuous Sobel arm's per-image optimum outputs (the owner asked to keep these for Prof. Maxwell) are not in
codebase-sobel. They are the 8 runs `pipeline_study/runs/e_sobel_cont.g_none.r_frozen*` (base, .cap40k, .l_hessian,
.l_laplacian, .l_mix and their .stopG variants; 155 solves). Each has its R map, L map, _optimum.json and _optimum.npz,
and all 8 were kept whole in batch 3.

## Not deleted: stale items blocked by the checks (batch 1)

- Cited in DECISIONS.md: illumination_edge/outputs/{p4_v2, det_v2, stress_lightness, stress_neutral_shadow,
  stress_partial}, training/outputs/phase7m/M/{e2e_cfg3_killed_visaria_keval_037, _keep_probe_timing},
  geometry/dedicated/baseline_output_batch2.
- Exposed by symlinks of kept worktrees (codebase-cbase, -confsub, -contour, -contour-d, -linking, -pipeline,
  -prep-8a, -reflection, -sobel each mirror every folder of illumination_edge/outputs): illumination_edge/outputs/{p4,
  stress_coincident, glossy_dev_annot_selftest, lightness_tag_selftest}; 7 __pycache__/.pytest_cache folders inside
  linked log_chromaticity/, metrics/ and image_data/.

## Moved, not deleted

- sd_flash.sh → ~/sd_flash.sh (untracked on training and consolidated).
- codebase-softlink/training/outputs/{lit_penalty, soft_link} → codebase/training/outputs/.
- codebase-prep-l2/edge_pipeline/outputs/phase7m_l2 records (804 files) → codebase/edge_pipeline/outputs/phase7m_l2/.
- codebase-prep-8r/edge_pipeline/outputs/{phase8r, phase8s} (53 files) → codebase-prep-8a/edge_pipeline/outputs/.
- log_chromaticity.zip (the agent-checkpoint blob a37c532f, 960,027,358 bytes, SHA-256 48087f74…) extracted to
  <Project>/cleanup_holding/ before the refs were deleted; waiting for an off-disk destination.

# Phase 2 Part A: paths, relocation, verification (2026-12-16; nothing deleted)

## Paths

- **project_paths.py** is the single source of truth for data roots: project, main, pipeline_study, report_assets,
  artifacts, image_data, vit_weights, da3, scratch, plus the Windows tools chrome, powershell and win_temp.
  - Values come from the untracked paths.local.json (template paths.example.json) or UI_PATH_<KEY> variables.
  - legacy("codebase-x") is a removed worktree's relocated data.
  - resolve_ref / portable handle "{codebase-x}/..." references in tracked configs.
  - `setup` prepares a fresh clone; `link-artifacts` links relocated folders into a checkout.
- **About 365 sites in about 155 files were rewritten.** The proof grep over tracked code, scripts and configs leaves
  only the four files named in the frozen manifests (illumination_edge/annotate_pairs.py, failure_review.py,
  optimize_patches.py, frozen_drafts/dperp/code/failure_review.py), which cannot change without breaking the frozen
  gate. Record files (results json, csv, md) keep the paths they recorded.
- **115 detector configs** now use "{codebase-sobel}/..." references. export_fields resolves them, and the five
  config writers write portable references.
- **Also fixed:**
  - the 11 shell scripts committed without the executable bit (core.fileMode is off on NTFS);
  - log_chromaticity/.python-version pins 3.12 (uv picked 3.14 and the offline sync failed).

## Relocation: copied to <Project>/artifacts/ (every file SHA-256-verified; originals stay until Part B)

Total 21.58 GB, 165 items, 0 mismatches. Copied symlinks that pointed into a removed worktree (1,907) were retargeted
to their relocated copies; none in artifacts/ dangles. Manifest: artifacts/RELOCATED.tsv; per-item verification:
artifacts/RELOCATED_verification.tsv.

| worktree | item | size | destination (artifacts/...) |
|---|---|---|---|
| codebase-cbase | illumination_edge/outputs/cbase_p1 (job list frozen_gates.json, step6 inputs), cbase_p1b, cbase_p2a, cbase_p2b, cbase_diag | 0.25 GB | codebase-cbase/<same> |
| codebase-confsub | illumination_edge/outputs/soft_step_conf, confidence_sub, soft_align | 0.78 GB | codebase-confsub/<same> |
| codebase-contour | illumination_edge/outputs/ceiling_contour | 0.54 GB | codebase-contour/<same> |
| codebase-contour-d | illumination_edge/outputs/contour_on_d | 1.73 GB | codebase-contour-d/<same> |
| codebase-linking | edge_pipeline/outputs/region_linking2 | 0.63 GB | codebase-linking/<same> |
| codebase-pipeline | edge_pipeline/outputs/test20 (test bundles), pipeline_study (weights exports, geometry prescreen), test20_validate_070, test20_validate_070_nocap | 6.56 GB | codebase-pipeline/<same> |
| codebase-prep-8a | edge_pipeline/outputs/phase8f (score model, per-image score caches, the B and C bundles) | 5.48 GB | codebase-prep-8a/<same> |
| codebase-prep-8a | phase8j/ext and phase8i/sam (read by codebase-3layer), phase8j annotation_queue and sam_log, every record file of phase8b/8e/8g/8i/8j, phase8a, 8c, 8d_rev, 8h, 8k–8s, segmodel records | 0.81 GB | codebase-prep-8a/<same> |
| codebase-reflection | training/outputs (surface_picker, region_failure link lists, reflection_sizing / labels) | 3.18 GB | codebase-reflection/<same> |
| codebase-sobel | illumination_edge/outputs (shadow_isd, fold_sign, cone_sweep, ceiling, ceiling2, isd_oracle, sobel_base, material_variants, shadow_guards, thin_veto, alpha, continuous_screen, ...) and the seven bundle folders' records | 1.62 GB | codebase-sobel/<same> |
| codebase-report | report_assets/continuation/work/worker.log, report/derived/three_layer/logs | 0.0 MB | codebase-report/<same> |

## Relocation: not copied

| worktree | item | size | class | regenerate with |
|---|---|---|---|---|
| codebase-linking | edge_pipeline/outputs/region_linking | 6.14 GB | regenerable, not regen-tested | region-linking tools (in consolidated) |
| codebase-contour | edge_pipeline/outputs/ceiling_contour_regions | 2.51 GB | regenerable, not regen-tested; these bundles failed their gate | ceiling-contour tools |
| codebase-prep-8a | phase8j/bundles12 + bundles17, phase8e/bundles, phase8b/bundles, phase8i/bundles, phase8g/bundles | 11.12 GB | regenerable, not regen-tested | edge_pipeline/tools/phase8{j,e,b,i,g}.py |
| codebase-prep-8a | segmodel/.venv | 5.6 GB | regenerable environment, not tested | pip install -r segmodel/packages.txt (record copied) |
| codebase-report | 11 uncommitted report_assets scripts | 0.1 MB | committed (report-assets d1949dc, merged) | — |
| codebase-report | report/final_report, final_report_md2tex.py, old_report.* | 9.6 MB | duplicate (identical in consolidated) | — |
| codebase-consolidated | edge_pipeline/outputs/phase8f (restored copy), paths.local.json | 0.4 MB | duplicate of edge_pipeline/pinned / local config | project_paths.py setup |
| all | __pycache__, .pytest_cache | < 1 MB | stale | — |

## Verification (all from the relocated paths)

- **Configuration 3 parity** (acharya_mrudula_048, acharya_mrudula_039; consolidated with `main` → the data
  checkout): 19 / 19 pre-solve files bit-identical on both (step meta differs only in runtime_s). Solve max |Δ log R|
  7.8e-5 and 5.0e-5, within the registered 1e-3 (DECISIONS 2026-12-03).
- **reports/section4 map** (acharya_mrudula_048 ISD, chroma16, chroma8): bit-identical.
- **Sobel regeneration** (baskar_akilan_051, scratch worktree at be67801 set up with `project_paths.py setup`, inputs
  from artifacts/): all 105 files verified.
  - 57 bundles reproduce their recorded content_hash when recomputed with the original metadata.
  - 48 other .npz files have file SHA-256s listed in the original records.
- **Fresh clone** of origin/consolidated (887bada), configured only with paths.local.json and `project_paths.py setup`;
  environments from the committed uv.lock via `uv sync --frozen --offline`; configuration 3 on acharya_mrudula_048:
  19 / 19 pre-solve files bit-identical, solve 8.5e-5 within 1e-3.

# Phase 2 Part B: worktree removal, regeneration tests, branches (2026-12-16)

## Safety rules followed

- **Before and after each removal or deletion:**
  - no process runs from codebase-3layer;
  - its 7 links resolve, and so do the 5 outside inputs its code reads;
  - its git gate (`codebase-reflection`, branch reflection-sizing) answers;
  - 0 of the 10,017 symlinks in kept locations dangle;
  - `git fsck` passes.
- **Order.** Each worktree was renamed `<name>.removing` first, checked, and only then deleted. Anything a kept
  checkout reads was copied and verified before its original was removed.

## Space freed

| step | freed |
|---|---|
| 11 worktrees removed, including the regen-tested phase8/region_linking bundles, ceiling_contour_regions and the old segmodel env | 49.38 GB |
| batch 1 re-evaluated: 4 uncited illumination_edge/outputs folders | 1.69 GB |
| pipeline_study: arrays of 14 runs after passing one-image re-solves | 13.00 GB |
| 12 branches (their objects stay reachable from the archive tags) | ~0 |
| **gross** | **64.07 GB** |
| added: record files copied to artifacts/ (0.27 GB), new segmodel/.venv in the main checkout (5.88 GB) | −6.15 GB |
| **net in Part B** | **57.92 GB** |

The 21.58 GB copied to artifacts/ in Part A was the price of removing the worktrees. Counted from the start of Phase 2,
the net gain is 36.34 GB.

## Regeneration tests (one train image, baskar_akilan_051; scratch worktree at a6a88d1; inputs from artifacts/)

Pass means bit-identical: every regenerated bundle reproduces the content_hash in its original metadata. All
passed, so only the arrays were deleted. Every record file (.json/.yaml/.log/.md/.png/.csv) of these folders is in
artifacts/<worktree>/<same path> (copied and SHA-256-verified; listed in artifacts/RELOCATED.tsv).

| folder (edge_pipeline/outputs/) | worktree | bundles tested | result | wall, one image | size deleted | regenerate with (consolidated, edge_pipeline/run_cpu.sh) |
|---|---|---|---|---|---|---|
| phase8b/bundles | prep-8a | 3 | bit-identical | 34 s | see note | `tools/phase8b_regions.py bundles` |
| phase8e/bundles/C | prep-8a | 6 | bit-identical | 85 s | see note | `tools/phase8e.py bundles --part C` |
| phase8g/bundles | prep-8a | 1 | bit-identical | 14 s | see note | `tools/phase8g.py bundles0` |
| phase8i/bundles | prep-8a | 1 | bit-identical | 12 s | see note | `tools/phase8i.py bundles` |
| phase8j/bundles12 | prep-8a | 6 | bit-identical | 35 s | see note | `tools/phase8j.py bundles12` (after phase8i) |
| phase8j/bundles17 | prep-8a | 1 | bit-identical | 13 s | see note | `tools/phase8j.py bundles17` (after phase8i) |
| region_linking (merge arms) | linking | 10 | bit-identical | 42 s (after the phi 1.5 region_sweep and combined_region prerequisites) | 6.14 GB | `tools/region_sweep.py run --phi 1.5`, `tools/combined_region.py build`, then `tools/region_linking.py merge_build` |
| ceiling_contour_regions | contour | not tested (owner ruling; failed their gate) | — | — | 2.51 GB | ceiling-contour tools |

The phase8 bundles together were 11.12 GB.
- **Test driver** (scratchpad, not committed): it calls each tool's own per-image function on the job list cut to
  one image.
- **phase8j input.** bundles12 and bundles17 read the phase8i bundle; the test used the regenerated phase8i bundle,
  which was already verified identical.
- **region_linking `descr/` and `groups/`** were copied whole (small, and record-like).

**segmodel environment** (owner rule: pin, rebuild, test, then delete the old copy).
- **Pin:** segmodel/requirements.txt (the exact freeze of the old env, 60 packages, torch 2.14.1, transformers 5.5.4)
  plus segmodel/.python-version (3.12), committed in d3c4594.
- **Fresh env** at codebase/segmodel/.venv, built offline in 3 min 56 s
  (`uv venv --python 3.12 segmodel/.venv && uv pip install --python segmodel/.venv/bin/python -r segmodel/requirements.txt`,
  run with --offline here).
  Its freeze equals the pin, and CUDA is available.
- **Test:** `dino_feats.py --model dinov3_hplus --scale 2 --stems baskar_akilan_051`, output to scratch, ran in
  6 min. Its features are bit-identical to pipeline_study/semseg/dinov3_vith16plus_s2/baskar_akilan_051.npz.
- **Result:** pass, so the old env (5.6 GB) was deleted with codebase-prep-8a.

## Worktrees removed (one at a time)

| worktree | branch | size | 3layer check after | compatibility folder left |
|---|---|---|---|---|
| codebase-report | report-assets | 0.24 GB | ok | — |
| codebase-consolidated | (detached) | 0.24 GB | ok | — |
| codebase-prep-8a | prep-8q | 23.48 GB | ok | yes (see below) |
| codebase-reflection | reflection-sizing | 3.36 GB | ok | yes (see below) |
| codebase-pipeline | pipeline-study | 6.75 GB | ok | — |
| codebase-contour-d | contour-on-d | 1.91 GB | ok | — |
| codebase-contour | ceiling-contour | 3.23 GB | ok | — |
| codebase-linking | region-linking | 6.95 GB | ok | — |
| codebase-confsub | confidence-sub | 0.97 GB | FAIL once, then ok on rerun (see below) | — |
| codebase-sobel | sobel-base | 1.81 GB | ok | — |
| codebase-cbase | cbase-p1 | 0.44 GB | ok | — |
| | **total** | **49.38 GB** | | |

About 21.58 GB of this had been copied to artifacts/ in Part A, and 0.27 GB of record files were copied in Part B.
The net disk gain is about 27.5 GB. The scratch regeneration worktree was also removed.

**The confsub check failure** was transient: the rerun right after it passed, and nothing had been deleted in between.
The script's output had been suppressed, so the cause is unknown. Since then the check logs its full output. An
earlier false failure came from the check matching my own shell's command line; the check now skips its own process
tree.

## Compatibility folders (temporary; remove both when three-layer merges)

codebase-3layer reads three paths inside removed worktrees, and its git gate reads a branch from one of them. These
folders keep those paths working; each holds a README_COMPAT.txt.

| folder | contents | why |
|---|---|---|
| <Project>/codebase-prep-8a/ | edge_pipeline/outputs/phase8j/ext/dms46 and phase8i/sam/masks, links to artifacts/codebase-prep-8a/... | inputs read by codebase-3layer by absolute path |
| <Project>/codebase-reflection/ | training/outputs/surface_picker (link to artifacts), plus .git: a shared clone (45 KB) with branch reflection-sizing | input read by codebase-3layer; its git gate runs `git -C codebase-reflection show reflection-sizing:illumination_edge/DECISIONS.md` (manifest SHA a32e62b8c355 verified after the move) |

## Branches deleted (each fully contained in consolidated; local archive/<branch> tags kept)

cbase-p1 0e4e310, ceiling-contour b95ffba, confidence-sub 8c426ab, contour-on-d 872c20d, metrics-v1 65f8c5c,
pipeline-study 7b96b55, prep-8q 11b05c9, reflection-sizing a99ebab, region-linking 6ed5b16, report-assets d1949dc,
sobel-base 1f7c5c2, training 4969916. Remaining local branches: consolidated, prep-8d-first, three-layer. No remote
branch was deleted.

## Batch 1, re-evaluated

**Deleted** (uncited; 1.69 GB):

| folder (codebase/illumination_edge/outputs/) | size | regenerate with |
|---|---|---|
| p4 | 1.25 GB | `illumination_edge/run.sh illum_edges.py features` + `apply --tag p4` (DECISIONS Phase 4; synthetic benchmark + originals) |
| stress_coincident | 0.23 GB | `illumination_edge/run.sh stress_coincident.py all` (seeded; build/detect/score) |
| glossy_dev_annot_selftest | 0.12 GB | `illumination_edge/run.sh glossy_annot.py selftest` (headless Chrome) |
| lightness_tag_selftest | 0.08 GB | annotate_pairs_v5.py --lightness-tag self-test (headless Chrome) |

**Kept:**
- **p4_v2, det_v2:** cited. They need the Phase 4 feature-cache machinery, and no one-image regeneration test was run.
- **stress_lightness, stress_neutral_shadow, stress_partial:** cited, and only partly regenerable: their p4_cache
  depends on p4 caches.
- **geometry/dedicated/baseline_output_batch2:** GPU geometry, not regeneration-tested.
- **e2e_cfg3_killed_visaria_keval_037, e2e_cfg3_keep_probe_timing:** deliberate records.
- **7 __pycache__ folders:** still reachable through codebase-3layer's links.

## pipeline_study arrays

**Kept whole:**
- the 16 runs cited by the final report (23.98 GB);
- the 20 test20, Sobel-arm and parity runs (4.4 GB).

**The 23 runs cited only in DECISIONS.md / METRICS.md (16.2 GB).** Pass needs two things:
- **the pre-solve input is bit-identical:** the run's bundle file reproduces the content_hash recorded in its stored
  _optimum.json, and the re-solve records the same content_hash;
- **the solve is within the registered 1e-3:** max |Δ log R| ≤ 1e-3 (DECISIONS 2026-12-03).

**Method.** `training/run.sh tools/pipeline_study.py worker --arm <PS>/arms/<run>.json --cap <cap> --imageset <set>
--stems <stem> --wid 0 --out <scratch>`, with the cap and image set taken from the run's _status file; consolidated
19be58e; one train stem per run; the cap40k c_disc_conf run holds only val stems, so it used one. All 14 tested runs
passed, and their arrays (.npz, .tiff) were deleted.
- **Kept:** every .json and .log.
- **Added:** each run folder now holds `_ARRAYS_DELETED.tsv`, listing every deleted array's path, size and SHA-256, so
  a regenerated array can be checked against it.

Wall times were 5 to 20 min per image, because the GPU was shared with another program; the stored solves took 0.5 to
3 min.

| run (pipeline_study/runs/) | stem | max \|Δ log R\| | wall | arrays deleted |
|---|---|---|---|---|
| c_ceil.g_none.r_frozen.cap40k | amir_adnan_096 | 8.6e-6 | 557 s | 0.19 GB |
| c_disc_conf.g_none.r_frozen.cap40k | acharya_mrudula_094 (val) | 2.2e-5 | 580 s | 0.12 GB |
| c_disc_conf.g_none.r_frozen.l_hessian | acharya_mrudula_073 | 4.0e-4 | 1,181 s | 0.30 GB |
| c_fuse_q02.g_none.r_frozen.cap40k | amir_adnan_096 | 1.9e-5 | 428 s | 0.19 GB |
| c_fuse_q02_step_objmask.g_none.r_frozen | acharya_mrudula_048 | 2.2e-5 | 292 s | 0.84 GB |
| d_ceil_a470.g_none.r_frozen | acharya_mrudula_076 | 1.4e-5 | 335 s | 0.43 GB |
| d_cont_L20.g_none.r_frozen | acharya_mrudula_048 | 9.1e-6 | 294 s | 1.53 GB |
| d_lvl_g.g_none.r_frozen | acharya_mrudula_076 | 3.1e-5 | 327 s | 0.43 GB |
| d_lvl_h.g_none.r_frozen | acharya_mrudula_048 | 3.0e-5 | 326 s | 1.53 GB |
| d_ratio_lo08.g_none.r_frozen | acharya_mrudula_048 | 2.4e-5 | 317 s | 1.53 GB |
| d_soft_conf.g_none.r_candlink | acharya_mrudula_048 | 1.2e-5 | 303 s | 1.53 GB |
| d_soft_conf.g_none.r_v2b_cand_c0.10_a200_g0.7 | acharya_mrudula_073 | 1.1e-5 | 314 s | 0.29 GB |
| e_cand.g_none.r_frozen | acharya_mrudula_048 | 9.5e-6 | 320 s | 2.05 GB |
| e_conf.g_none.r_frozen | acharya_mrudula_048 | 1.4e-5 | 300 s | 2.05 GB |
| | | | **total** | **13.00 GB** |

**Not tested, kept whole (9 runs, 3.20 GB):**
- **the six test20 runs:** a_cfg3, c_disc_conf, c_fuse_q02_step, d_soft_conf.r_cand, d_soft_conf.l_mix and
  d_soft_conf, each `.test20`. Re-solving a test image would be a second test look, which the protocol does not
  allow.
- **c_fuse_q02_step.detcheck and d_soft_conf.l_mix.overcap240k:** one-solve determinism and over-cap probes. The
  arrays are the record.
- **_conv:** convergence diagnostics from pipeline_conv.py, not worker solves, so the worker recipe does not apply.

## Keep constraints found while removing (do not delete while three-layer is active)

- **Read through codebase-3layer's links:**
  - in the main checkout, edge_pipeline/outputs/{bundles, fresh38, geom_nolap, phase4b, phase4c, phase5, regions,
    sizing};
  - 71 illumination_edge/outputs folders;
  - the cone_sweep and isd_oracle masks.
- **Absolute paths in arm records.** 23 historical pipeline_study arm JSONs (pipeline_study/arms/) name
  codebase-reflection link lists (17) and codebase-softlink lit_penalty files (6) by absolute path. They are
  records and were left unedited. To re-run one of those arms, point it at artifacts/codebase-reflection/... or
  regenerate the soft-link lit penalty.

## Mistakes in this part

- **A failed check went unnoticed.** Before the reflection removal, the check output was piped through `tail`, which
  hid a failed pre-check. That failure was the self-matching false positive. Nothing was deleted: the worktree was
  still at codebase-reflection.removing. The check now logs to a file and the script stops on a failure.
- **Six files lost their import.** The Phase 2 path rewrite added no `project_paths` import to six files that
  already used `PP` as the pd_param alias: illumination_edge/precision_char.py, training/tools/cpu_solve.py,
  phase7m_L.py, phase7m_L2.py, phase7m_M.py and pipeline_study.py. Their path calls raised NameError, which is how
  the first pipeline_study re-solves failed. Fixed with the alias PJ in 19be58e. A check over all 987 tracked .py
  files now finds no unbound project_paths alias.

## Final verification (after every removal and deletion)

- **Configuration 3 parity from the main checkout** (consolidated 19be58e, acharya_mrudula_048,
  `edge_pipeline/run.sh tools/e2e_optimum.py <image> --out <scratch> --set glossy_confirm`, 642 s):
  - 19 / 19 pre-solve files are bit-identical. The step meta differs only in runtime_s.
  - The solve's max |Δ log R| is 8.9e-5, within the registered 1e-3 (DECISIONS 2026-12-03). As in Part A, it lies
    just outside the 7.7e-5 GPU rerun envelope; the GPU was shared during this run.
- **Dangling symlinks:** 0 in codebase, codebase-3layer, artifacts, pipeline_study, report_assets and the two
  compatibility folders.
- **codebase-3layer check:** ok before and after the pipeline_study deletion. No process ran from it.
- **Fast-forward check:** origin/main (066de2a) and origin/consolidated (a6a88d1) are both ancestors of consolidated.
