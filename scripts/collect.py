import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

RUNS = Path("results/runs")
LOOKS = np.array([0, 100, 200, 300])


def parse(folder):
    parts = folder.name.split("_")
    kind = parts[2] if len(parts) == 4 else "blank"
    return folder.parent.name, int(parts[0][1:]), parts[1], kind, int(parts[-1][1:])


def steps_ran(state):
    moving = (state != 0).any(-1)
    return state.shape[1] - np.argmax(moving[:, ::-1], axis=1)


def glitch_mean(x, g):
    return np.array([np.nanmean(x[i][g[i]]) if g[i].any() else np.nan for i in range(len(x))])


def load_run(f):
    key = parse(f.parent)
    stage, seed, mode, kind, dur = key
    eps = json.load(open(f))["per_task"][0]["metrics"]["per_episode"]
    df = pd.DataFrame(eps).rename(columns={"episode_ix": "episode", "seed": "env_seed"})
    df["success"] = df["success"].astype(int)
    df = df.assign(stage=stage, seed=seed, mode=mode, kind=kind, duration=dur)
    npz = f.parent / "rvp.npz"
    if not npz.exists():
        return key, df, None
    d = dict(np.load(npz))
    n = len(df)
    onset = d["onset"][:n].astype(int)
    g = d["glitched"][:n].astype(bool)
    state = d["state"][:n]
    reward = d["reward"][:n]
    ran = steps_ran(state)
    df["onset"] = onset
    df["onset_stage"] = [reward[i, o - 1] if o > 0 else 0 for i, o in enumerate(onset)]
    df["look_in_glitch"] = ((LOOKS >= onset[:, None]) & (LOOKS < onset[:, None] + dur)).any(1)
    for name in ("action_error", "share", "shared"):
        if name in d:
            df[name] = glitch_mean(d[name][:n], g)
    if "action_error" in d:
        e = d["action_error"][:n]
        end = onset + dur
        df["action_error_after"] = [np.nanmean(e[i, s:min(s + 100, r)]) if s < r else np.nan
                                    for i, (s, r) in enumerate(zip(end, ran))]
    return key, df, state


def main():
    frames, states = [], {}
    for f in sorted(RUNS.glob("*/*/eval_info.json")):
        key, df, state = load_run(f)
        frames.append(df)
        if state is not None:
            states[key] = state
    eps = pd.concat(frames, ignore_index=True)
    eps["drift"] = np.nan
    for (stage, seed, mode, kind, dur), state in states.items():
        ref = states.get((stage, seed, mode, kind, 0))
        if ref is None:
            continue
        rows = eps.index[(eps["stage"] == stage) & (eps["seed"] == seed) & (eps["mode"] == mode)
                         & (eps["kind"] == kind) & (eps["duration"] == dur)]
        m = min(len(rows), len(state), len(ref))
        gap = np.abs(state[:m] - ref[:m]).mean(-1)
        ran = np.minimum(steps_ran(state[:m]), steps_ran(ref[:m]))
        onset = eps.loc[rows[:m], "onset"].to_numpy().astype(int)
        eps.loc[rows[:m], "drift"] = [gap[i, o:r].mean() if r > o else np.nan
                                      for i, (o, r) in enumerate(zip(onset, ran))]
    Path("results").mkdir(exist_ok=True)
    eps.to_csv("results/episodes.csv", index=False)
    print(f"{len(eps)} episodes from {len(frames)} runs -> results/episodes.csv")


if __name__ == "__main__":
    main()
