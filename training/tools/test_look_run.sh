#!/usr/bin/env bash
# The single registered test look (027b12f; pipeline_eval --test-look 6bfc8d8; test_look.py 81660a2). Run once.
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"                 # repository root (project_paths.py)
SP="$(python3 "$REPO/project_paths.py" scratch)/test_look"; mkdir -p "$SP"
PS="$(python3 "$REPO/project_paths.py" pipeline_study)"; EV="$PS/eval"
python3 "$REPO/training/tools/test_look_preflight.py" > $SP/test_look_preflight.json || { echo "PREFLIGHT FAILED"; cat $SP/test_look_preflight.json; exit 1; }
test ! -e "$EV/TEST_LOOK_STARTED" || { echo "marker exists: refused"; exit 1; }
STEMS=$(cat "$PS/manifests/test20_stems.txt" | tr '\n' ' ')
RUNS="a_cfg3.g_none.r_frozen c_fuse_q02_step.g_none.r_frozen d_soft_conf.g_none.r_frozen c_disc_conf.g_none.r_frozen d_soft_conf.g_none.r_cand d_mix"
RD=""; for r in $RUNS; do RD="$RD $r=$SP/tl_$r"; done
cd "$REPO/training"
./grade.sh tools/pipeline_eval.py --test-look --stage test_look --stage-kind weights --set test20 --stems $STEMS --runs $RUNS --ref a_cfg3.g_none.r_frozen --run-dir $RD --no-panels --allow-mixed-cap --out "$EV/test_look" > $SP/test_look_eval.log 2>&1
./grade.sh tools/test_look.py --rows "$EV/test_look/rows.json" --map cfg3=a_cfg3.g_none.r_frozen final=c_fuse_q02_step.g_none.r_frozen d=d_soft_conf.g_none.r_frozen c=c_disc_conf.g_none.r_frozen dmix=d_mix reg=d_soft_conf.g_none.r_cand --final-name c_fuse_q02_step --final-kind weights --out "$EV/test_look/protocol" > $SP/test_look_protocol.log 2>&1
echo done
