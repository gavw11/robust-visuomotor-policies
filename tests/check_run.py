"""Sanity-check one finished run folder (from your sweep or a manual lerobot-eval).

    python tests/check_run.py results/runs/pilot/s1_mean_d50
    python tests/check_run.py results/runs/pilot/*          (several at once)

Checks eval_info.json and your rvp.npz against the log format in Module 18. Prints PASS/FAIL per check.
"""

import json
import sys
from pathlib import Path

import numpy as np

ok_all = True


def check(cond, msg):
    global ok_all
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok_all &= bool(cond)


def main(folder):
    f = Path(folder)
    print(f"\n{f}")
    info_path = f / "eval_info.json"
    check(info_path.exists(), "eval_info.json exists (lerobot-eval finished)")
    if not info_path.exists():
        return
    eps = json.load(open(info_path))["per_task"][0]["metrics"]["per_episode"]
    n = len(eps)
    check(n > 0, f"eval_info.json has per-episode results ({n} episodes)")
    try:
        dur = int(f.name.split("_d")[-1])
    except ValueError:
        dur = None
    npz = f / "rvp.npz"
    check(npz.exists(), "rvp.npz exists (your hooks ran and saved logs)")
    if not npz.exists():
        return
    d = dict(np.load(npz))
    for key in ("onset", "glitched", "state", "reward"):
        check(key in d, f"rvp.npz has '{key}'")
    if not all(k in d for k in ("onset", "glitched")):
        return
    g, onset = d["glitched"].astype(bool), d["onset"]
    check(g.shape[0] >= n, f"glitched has a row per episode ({g.shape[0]} rows, {n} episodes)")
    g, onset, T = g[:n], onset[:n], g.shape[1]
    if "state" in d:
        st = d["state"]
        check(st.ndim == 3 and st.shape[1] == T and st.shape[2] == 14, f"state is (episodes, steps, 14): got {st.shape}")
    if dur is not None:
        if dur == 0:
            check(not g.any(), "duration 0: no step is glitched")
        else:
            check(((onset >= 0) & (onset <= 400 - dur)).all(), f"every onset is in 0..{400 - dur}")
            if dur >= 400:
                check((onset == 0).all(), "duration 400: onset is 0")
            ran = np.full(n, T)  # steps each episode really ran; zero rows at the end of state are padding
            if "state" in d:
                ran = T - np.argmax((d["state"][:n] != 0).any(-1)[:, ::-1], axis=1)
            want = np.clip(ran - onset, 0, dur)
            check((g.sum(1) == want).all(), f"each episode is glitched for exactly {dur} steps (or until the episode ends)")
            first = np.array([np.argmax(r) if r.any() else -1 for r in g])
            has = g.any(1)
            check((first[has] == onset[has]).all(), "each glitch starts at its episode's onset")
    if "share" in d:
        s = d["share"][:n]
        check(((s >= 0) & (s <= 1)).all(), "share (corrupted fraction) is between 0 and 1")
        if dur == 0:
            check((s == 0).all(), "duration 0: share is always 0")
    if f.resolve().parent.name == "error":
        for key in ("action_error", "shared"):
            check(key in d, f"rvp.npz has '{key}' (RVP_CF was on)")
    if "action_error" in d and dur:
        e = d["action_error"][:n]
        check(np.isfinite(e[g]).all(), "action_error is a number on every glitched step")
    if "reward" in d:
        r = d["reward"][:n]
        check(((r >= 0) & (r <= 4)).all(), "reward is between 0 and 4 (transfer cube stages)")
        max_r = np.array([e["max_reward"] for e in eps])
        check(np.allclose(r.max(1), max_r[: r.shape[0]]), "max of your logged reward matches eval_info's max_reward (rows line up)")


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        main(folder)
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)
