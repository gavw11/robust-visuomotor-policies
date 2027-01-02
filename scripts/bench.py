"""Design bench: replays the plans saved by the tuning runs through YOUR plan_score and plan_flag.

    python scripts/bench.py                  # table, noise levels, and figures/bench_profile.png
    python scripts/bench.py --episodes 0 3   # also draws the raw score of these episodes
    python scripts/bench.py --check          # stage 7: does the replay give what the robot computed live?

Uses only runs on tuning episodes (seed 1, env seed 3000). It refuses to look at blocked-view runs.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from detector import detector_scores, glitch_delays, jump_step, live_steps, plan_flag, plan_score, simple_flag

RUNS = Path("results/runs")


def replay(plans):
    """plans (E, T, 100, 14) -> scores and flags, both (E, T), made exactly like the hook does it."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    saved, flags, scores = [], [], []
    for t in range(plans.shape[1]):
        saved.append(torch.from_numpy(plans[:, t]).to(dev))
        if len(saved) > 100:
            saved.pop(0)
        older = flags[-(len(saved) - 1):] if len(saved) > 1 else []
        older = torch.stack(older) if older else torch.zeros(0, len(plans), dtype=torch.bool, device=dev)
        scores.append(plan_score(saved, older))
        flags.append(plan_flag(torch.stack(scores)))
    return torch.stack(scores, 1).cpu().numpy(), torch.stack(flags, 1).cpu().numpy()


def replay_pixels(d):
    """The two pixel checks, redone from the logs with the BLACK, SAME and JUMP you have now."""
    simple = simple_flag(torch.from_numpy(d["bright"]), torch.from_numpy(d["change"]))
    pics = torch.from_numpy(d["pic"])
    trusted, flags = torch.full_like(pics[:, 0], float("nan")), []
    for t in range(pics.shape[1]):
        _, flag, trusted = jump_step(pics[:, t], trusted, simple[:, t])
        flags.append(flag)
    return simple.numpy(), torch.stack(flags, 1).numpy()


def line(name, pred, d, live):
    g = d["glitched"].astype(bool)
    after = np.zeros_like(g)
    for i, row in enumerate(g):
        if row.any():
            end = int(np.nonzero(row)[0].max()) + 1
            after[i, end:end + 100] = True
    s = detector_scores(pred[live], g[live])
    quiet = live & ~g & ~after
    delay = np.asarray(glitch_delays(pred & live, g & live), float)
    caught = np.isfinite(delay)
    out = f"  {name:7s}"
    if g.any():
        out += f" caught {caught.sum():3d}/{len(delay):<3d}"
        out += f" delay {np.median(delay[caught]):5.1f}" if caught.any() else " delay   -  "
        out += f" recall {s['recall']:6.1%} precision {s['precision']:6.1%}"
        out += f" | false alarms: after glitch {pred[after & live].mean():6.1%}, other clean steps {pred[quiet].mean():6.1%}"
    else:
        out += f" no glitch: false alarms {s['false_alarm_rate']:6.1%} of steps"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, nargs="*", default=[])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    folders = [f for s in (["rehearse"] if args.check else ["tune", "tune_freeze"]) for f in sorted((RUNS / s).glob("*/"), key=lambda p: int(p.name.split("_d")[-1]))]
    folders = [f for f in folders if (f / "rvp.npz").exists()]
    if not folders:
        raise SystemExit("no runs to replay yet: run the " + ("rehearse" if args.check else "tune and tune_freeze") + " stage first")
    noise, profiles = None, {}
    for f in folders:
        assert "block" not in f.name, "the blocked view is the held-out test: don't tune on it"
        d = dict(np.load(f / "rvp.npz"))
        live, g = live_steps(d["reward"]), d["glitched"].astype(bool)
        score, flag = replay(d["plans"])
        simple, jump = replay_pixels(d)
        print(f.name)
        if args.check:
            gap = np.abs(score - d["score_plan"])[live].max()
            print(f"  biggest score difference, replay vs live: {gap:.6f}, flags that differ: {(flag != d['flagged_plan'])[live].sum()}")
            print(f"  pixel checks, flags that differ: simple {(simple != d['flagged_simple'])[live].sum()}, jump {(jump != d['flagged_jump'])[live].sum()}")
            continue
        print(line("simple", simple, d, live))
        print(line("jump", jump, d, live))
        print(line("plan", flag, d, live))
        if not g.any():
            noise = score[live]
        else:
            rel = np.full((len(g), 250), np.nan)
            for i, o in enumerate(d["onset"].astype(int)):
                for j in range(250):
                    t = o - 50 + j
                    if 0 <= t < 400 and live[i, t]:
                        rel[i, j] = score[i, t]
            seen = np.isfinite(rel).sum(0) >= 5
            mid = np.full(250, np.nan)
            mid[seen] = np.nanmedian(rel[:, seen], axis=0)
            profiles[f.name] = mid
        if args.episodes:
            fig, axes = plt.subplots(len(args.episodes), 1, figsize=(9, 2.4 * len(args.episodes)), squeeze=False, sharex=True)
            for ax, e in zip(axes[:, 0], args.episodes):
                ax.plot(np.where(live[e], score[e], np.nan))
                ax.fill_between(range(400), 0, 1, where=g[e], alpha=.2, color="tab:red", transform=ax.get_xaxis_transform())
                ax.set_title(f"{f.name}, episode {e} (red = glitch on)", fontsize=9)
            axes[-1, 0].set_xlabel("step")
            fig.tight_layout()
            fig.savefig(f"figures/bench_{f.name}.png", dpi=130)
            plt.close(fig)
    if args.check:
        return
    if noise is not None:
        q = [.5, .9, .95, .99, .995, .999]
        print("\nscore on clean steps, no glitch at all:", ", ".join(f"{p:.1%} are below {v:.4g}" for p, v in zip(q, np.quantile(noise, q))))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, y in profiles.items():
        ax.plot(range(-50, 200), y, label=name, linestyle="--" if "freeze" in name else "-")
    if noise is not None:
        ax.axhline(np.quantile(noise, .99), color="gray", linestyle=":", label="99% of clean steps are below this")
    ax.set_xlabel("steps since the glitch started")
    ax.set_ylabel("your score (median episode)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/bench_profile.png", dpi=150)
    print("saved figures/bench_profile.png")


if __name__ == "__main__":
    main()
