# CPU solver feasibility (branch cpu-solve, from training 57f3b89), 2026-12-12

Driver: training/tools/cpu_solve.py + cpu_solve.sh. Run records (untracked, not committed) are under
cpu_solve/timing/, cpu_solve/compare_*.json, cpu_solve/grade_*.json in this worktree. Configuration 3 (frozen C3B bundle, first derivative,
cap 20k, pd_fast.solve kind an_bg, the harness's arguments), CUDA hidden, torch 2.14.1 Inductor C++/OpenMP backend.
Nothing written under pipeline_study/.

## 1. Compile / device
- Solver = pure torch ops, torch.compile(fullgraph=True, dynamic=False); device follows the tensors. CUDA-only bits:
  torch.cuda.synchronize() in pd_fast.solve / pd_terms.solve_fast (shimmed to a no-op) and device="cuda" in the harness.
  No kernel rewrite needed.
- Inductor's g++ line is unquoted: paths with spaces fail. Interpreter via ~/.cache/cpu_solve/venv symlink, cache there.
- Default compile on CPU: one fused kernel with ~22k vector temporaries (DT's slice adds inlined as masked blends):
  4.0 it/s at 8 threads (worse than eager, 11.4 it/s). Inductor realize thresholds = 8: 28.8-29.7 it/s. Used throughout.

## 2. Timing, amir_adnan_005 (1023x768), cap 20k (all stopped at the cap, gap 0.00317; GPU 0.00318)
| run | it/s per proc | solve s | compile s | wall s/image | images/h (makespan) |
|---|---|---|---|---|---|
| 1 x 8 thr | 29.7 | 673 | 57 | 744 | 4.8 |
| 1 x 16 thr | 36.5 | 548 | 68 | 627 | 5.7 |
| 1 x 24 thr | not run: 24 threads alone reach the load cap of 24 | | | | |
| 2 x 8 thr (080, 071) | 18.1 / 20.5 | 1103 / 974 | 43 / 42 | 1154 / 1024 | 6.0 (1192 s) |
| 3 x 5 thr (005, 080, 071) | 15.5 / 13.9 / 14.4 | 1293-1438 | 41-62 | 1342-1511 | 6.9 (1567 s) |
3 x 8 not run (24 threads). Cold compile (empty cache) 77 s. Memory-bandwidth bound: combined 29.7 -> 38.7 -> 43.8 it/s.
GPU: ~103 images/h, 8.1 s per 10k iterations (median, 199 Stage 1 first-derivative solves).

## 3. Parity vs GPU configuration-3 solves (runs/parity; and a_cfg3 Stage 1 for 005)
- Set 1 (1x8 for 005, 2x8 for 080/071): max |d log R| = |d log L| = 3.2e-4, 5.2e-4, 3.1e-4; vs a_cfg3 005: 3.3e-4. Pass.
  Graded pairs: 262/262 same ids, 0 changed at tau 0.10 and 0.30; |d nL|, |d nR| <= 4.7e-5. Pass.
- Set 2 (3x5): 2.8e-4, 5.2e-4, 4.6e-4. Pass. Pairs: 0 changed at both; |d nL|, |d nR| <= 5.8e-5. Pass.
- For scale: GPU vs Part M reference drift was 2-3e-5 (runs/parity/parity_solve.json).

## 4. Hessian (pd_terms committed, e0dbcd9), 005, 8 threads, cap 10k
516 s / 10k (19.4 it/s), compile 75 s, vs first derivative 336 s / 10k: 1.53x. (k = 0.359 by variant_scale's recipe,
computed on CPU, not stored.) Ran alongside the light set-2 compare/grade (<= 3 threads).
