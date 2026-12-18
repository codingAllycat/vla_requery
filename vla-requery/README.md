# When to Re-query a VLA Policy

**Why re-query schedulers do not help VLAs under inference delay: a mathematical bound and experimental verification.**

📄 [Paper (PDF, 6 pages)](paper/Why_ReQuery_Schedulers_Do_Not_Help_VLAs.pdf) · Final project, ROB-GY 6323 Optimal Control & Reinforcement Learning, NYU Tandon (Fall 2026)

---

## TL;DR

Vision-Language-Action (VLA) models are slow (one SmolVLA call ≈ 370 ms on an A100, over 7× the 50 ms control period), so they output a *chunk* of actions and the robot executes the first *h* before asking again. Re-querying more often reacts faster to disturbances but costs more GPU time. A natural idea is an adaptive **re-query scheduler**: query rarely in normal operation, immediately after something goes wrong.

I built a **latency-realistic evaluation** in which the simulator keeps running while the VLA is thinking, and found:

1. **A short fixed interval wins.** Asynchronous execution with h = 8 reaches **80.0%** success (zero-delay reference: 81.1%) and is the best method under every push condition. It beats Real-Time Chunking (RTC) and both of my schedulers (rule-based and Q-learning).
2. **Scheduler gains come from querying more often, not from information.** At the same number of queries per episode, the divergence-based scheduler is indistinguishable from a fixed *h* (Fig. 1).
3. **A bound that predicts this in advance.** I derived an upper bound on any scheduler's gain from the mutual information $I(Z;O)$ between disturbance and signal, the detection delay, and the task's reaction deadline. Predicted *before* running a perfect oracle trigger in 13 settings, all 7 settings predicted to give no gain showed none, and positive predictions were upper bounds (observed gain ≤ ~5 pp vs +11 to +16 pp from querying more often).

<p align="center">
  <img src="assets/fig1_query_matched_comparison.png" width="85%"><br>
  <em>Fig. 1. Query-matched comparison. Schedulers (orange) and realistic sensors (green) lie on the fixed-h curve; choosing <b>when</b> to query from perfect information (blue, oracle) adds only a few pp.</em>
</p>

<p align="center">
  <img src="assets/fig2_predicted_vs_observed_gain.png" width="55%"><br>
  <em>Fig. 2. Predicted vs. observed oracle gain. Every no-gain prediction held; positive predictions act as an upper bound.</em>
</p>

## Main results (LIBERO-Object, SmolVLA, delay d = 4 steps, 90 paired episodes per method)

| Method | Success (%) | None / Mild / Moderate push | Queries / episode |
|---|---|---|---|
| sync-50 (standard open-loop chunking) | 55.6 | 56.7 / 73.3 / 36.7 | 4.3 |
| sync-8 | 66.7 | 76.7 / 73.3 / 50.0 | 19.8 |
| **async-8** | **80.0** | **93.3 / 86.7 / 60.0** | 21.1 |
| RTC-8 (w = 10 / tuned w = 3) | 61.1 / 73.3 | – | 24.0 / 22.5 |
| Rule-based divergence scheduler A | 53.3 / 51.1 | – | 21.2 / 16.0 |
| Q-learning scheduler B (3 seeds) | 53.0 | – | 15.9 |
| sync-8, zero delay (reference) | 81.1 | 96.7 / 90.0 / 56.7 | 21.5 |

## What I did

- **Built a latency-realistic VLA evaluation loop** on top of LeRobot (`final/rtc_eval.py`): sync / async / RTC execution, measured or emulated inference delay, object-push disturbances, plan-divergence and Q-learning schedulers, oracle and random triggers, and simulated noisy sensors (object tracker, planar LiDAR). Results are paired across methods (same task, initial state and push draws).
- **Designed and ran ~40 experiment configurations (several thousand episodes)** on an A100 Slurm cluster: baselines, h sweeps, RTC guidance weights, Q-learning penalty sweep, strong-push settings, query-matched controls and a signal-quality sweep. Wrote watchdog / resubmission tools for an unstable burst cluster.
- **Implemented two re-query schedulers**: a rule-based plan-divergence trigger and a tabular semi-Markov Q-learning scheduler.
- **Derived the theory** (paper Sec. V): win condition at equal query budget, a half-interval rule for detection delay, an information bound $G \le \Delta\min\{\sqrt{I(Z;O)/2},\,2\pi(1-\pi)\}$ via Pinsker's inequality, a Hoeffding-based sample-complexity bound explaining why the Q-scheduler could not learn, and a reaction-deadline bound estimated with Kaplan–Meier.
- **Predicted, then verified**: estimated $I(Z;O)$ (Miller–Madow correction + permutation test) and a logistic reaction-time model from base runs, predicted oracle gains, then ran the oracle.
- **Found and fixed silent evaluation errors**, e.g. a camera-resolution mismatch (360 px vs. the checkpoint's 256 px) that lowered SmolVLA's success, and an oracle-timing bug; then re-ran all affected experiments and audited every configuration. All problems and fixes are logged in [`docs/ISSUES_LOG.md`](docs/ISSUES_LOG.md).
- Earlier stage: π0.5 h-sweep and a first Q-learning scheduler on LIBERO (`earlier/`).

## Repository layout

```
paper/                 final report (PDF)
assets/                figures used in this README
final/                 final experiments (used for the paper)
  rtc_eval.py          main evaluation loop: sync / async / RTC, fixed h, push perturbations,
                       plan-divergence scheduler (--adapt_thr), Q-learning scheduler (--q_mode),
                       oracle re-query (--oracle_tau), random re-query control (--rand_trigger),
                       miss / false-alarm signals, noisy object tracker (--pt_*), planar LiDAR (--lidar_*)
  fix_oracle.py        patch for the oracle tau=0 bug (already applied; kept as a record)
  slurm/               Slurm jobs that produced each result set (table below)
  analysis/            logs -> numbers (CPU); run_final_analysis.sh = order used for the paper
  figures/             figure scripts (some numbers hard-coded from the analysis output)
  tools/               status checks and resubmission helpers for the HPC cluster
  results/             short result summaries (markdown)
earlier/               earlier stage (midterm presentation)
  libero_sweep_pi05/   pi0.5 synchronous h sweep
  qlearn_pi05/         tabular Q-learning h-scheduler on pi0.5
docs/                  ISSUES_LOG.md (problems and fixes), CODE_GUIDE_ko.md (file guide, Korean)
```

## Environment

- LeRobot commit `56d1c5b1829bb3f06e719f1bd80441bb117de77d`, Python 3.12 via `uv`,
  `pip install -e ".[libero,pi,smolvla]"`, `MUJOCO_GL=egl`
- Model `lerobot/smolvla_libero`, revision `a24f1f380461b665158d52acd140152c79e8b36d`; always pass `--policy.compile_model=false`
- Camera 256×256 (`--res 256`, the checkpoint's training resolution; LeRobot's default 360 lowers success)
- GPU: NVIDIA A100-SXM4-40GB on an HPC Slurm cluster. Paths (`/scratch/YOUR_NETID/...`) and the Slurm account in the scripts are cluster-specific; edit them for your machine.

Results are written to `$SCRATCH/rtc_eval/<root>/<suite>/<method>/eval_log.jsonl` (one JSON line per episode).

## Which job made which result

| Slurm script | Experiment |
|---|---|
| `run.sbatch full256` | 12 baselines (sync h50/h8, async h8, RTC h8, RTC s=d; measured / fixed 200 ms / zero delay) + scheduler A (idx 12, 13) |
| `res256.sbatch` | 256 px resolution check (zero delay, no push, h = 1/10/50) |
| `hsweep.sbatch` | async fixed-h sweep h = 5/12/16/32/45 (d = 4) |
| `rtcw.sbatch` | RTC guidance weight |
| `q.sbatch`, `qwatch.*` | Q-learning scheduler on RTC, λ sweep |
| `strong.sbatch` | strong push (4–8 cm) |
| `pilot.sbatch` | search for settings where timing matters (trigger distance × delay) |
| `verify.sbatch` | paired h24 base vs oracle τ = 0, 180 episodes per setting |
| `sensor.sbatch` | signal-quality sweep (oracle τ, misses, false alarms, random, tracker, LiDAR) |
| `divsched.sbatch` | plan-divergence scheduler on the positive settings |
| `hctl.sbatch` | query-matched fixed-h controls (h5, h8) |
| `oracle.sbatch` | 8 cm push oracle sweep (its τ = 0 results came from the buggy version and are superseded) |
| `check_baseline.sbatch`, `check_init.sbatch` | diagnostics (stock `lerobot-eval` vs. our loop) |

## Credits

Course project (Project 13) with Ritesh Doijode, Rishabh Malhotra and He Huang, who are co-authors of the report. Built on [LeRobot](https://github.com/huggingface/lerobot), [SmolVLA](https://arxiv.org/abs/2506.01844), [LIBERO](https://arxiv.org/abs/2306.03310) and [Real-Time Chunking](https://arxiv.org/abs/2506.07339).

## License

MIT, see [LICENSE](LICENSE).
