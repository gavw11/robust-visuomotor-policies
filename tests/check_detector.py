"""Checks that the detector settings really took effect in finished runs.

    python tests/check_detector.py results/runs/tune/*/ results/runs/tune_freeze/*/

It never prints how well a detector did, so it's safe to use on blocked-view runs.
Use it next to check_run.py, which checks everything else.
"""

import sys
from pathlib import Path

import numpy as np

ok_all = True


def check(cond, msg):
    global ok_all
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok_all &= bool(cond)


def window_share(flags):
    """Share of the last 100 steps (or fewer, early on) that were flagged: what the vote should have dropped."""
    c = np.cumsum(np.pad(flags.astype(float), ((0, 0), (1, 0))), axis=1)
    t = np.arange(1, flags.shape[1] + 1)
    lo = np.maximum(t - 100, 0)
    return (c[:, t] - c[:, lo]) / (t - lo)


def main(folder):
    f = Path(folder)
    print(f"\n{f}")
    parts = f.name.split("_")
    mode, kind = parts[1], parts[2] if len(parts) == 4 else "blank"
    npz = f / "rvp.npz"
    check(npz.exists(), "rvp.npz exists")
    if not npz.exists():
        return
    z = np.load(npz)
    d = {k: z[k] for k in z.files if k != "plans"}
    g = d["glitched"].astype(bool)
    need = ["bright", "change", "center"]
    missing = [k for k in need if k not in d]
    check(not missing, "bright, change and center are logged" + (f" (missing: {missing})" if missing else ""))
    if missing:
        return
    ran = np.zeros_like(g)
    for i in range(0, len(g), 10):          # batches of 10 can stop early together
        s = (d["state"][i:i + 10] != 0).any(-1).any(0)
        ran[i:i + 10, : int(s.nonzero()[0].max()) + 1] = True
    if g.any():
        on = g & ran
        if kind == "blank":
            check((d["bright"][on] == 0).all(), "blank: the picture is fully black on every glitched step")
        elif kind == "block":
            check(np.allclose(d["center"][on], 0.5), "block: the middle pixel is 0.5 on every glitched step")
            check((d["bright"][on] > 0).all(), "block: the rest of the picture is still there")
        elif kind == "freeze":
            first = on & ~np.pad(on, ((0, 0), (1, 0)))[:, :-1]
            check((d["change"][on & ~first] == 0).all(), "freeze: the picture never changes during the glitch")
            check((d["bright"][on] > 0).all(), "freeze: the picture is not black")
        clean = ran & ~g
        check((d["bright"][clean] > 0).all(), "clean steps are never black")
    if "flagged_simple" not in d:
        print("  note  no detector logs yet (fine for the gate stage)")
        return
    for k in ("flagged_simple", "flagged_jump", "flagged_plan"):
        check(k in d and d[k].dtype == bool and d[k].shape == g.shape, f"{k} is True/False with shape {g.shape}")
    check("score_plan" in d and np.isfinite(d["score_plan"]).all(), "score_plan has no NaN or infinity")
    check("score_plan" in d and (d["score_plan"][:, 0] == 0).all(), "score_plan is 0 at step 0")
    check("score_jump" in d and np.isfinite(d["score_jump"]).all(), "score_jump has no NaN or infinity")
    if "flagged_jump" in d:
        check((d["flagged_jump"] | ~d["flagged_simple"])[ran].all(), "jump flags every step that simple flags")
    truth = {"simple": d.get("flagged_simple"), "jump": d.get("flagged_jump"), "plan": d.get("flagged_plan")}.get(mode, g)
    if "dropped" in d and truth is not None:
        gap = np.abs(d["dropped"] - window_share(truth))[ran]
        check(gap.max() < 1e-4, f"rule {mode}: the vote used the right flags" + ("" if mode in ("simple", "jump", "plan") else " (true ones, for logging)"))
    else:
        check(False, "dropped is logged")
    if f.resolve().parent.name in ("tune", "tune_freeze", "rehearse"):
        check("plans" in z.files, "plans are saved (RVP_PLANS took effect)")
        if "plans" in z.files:
            p = z["plans"]
            check(p.shape == (*g.shape, 100, 14), f"plans has shape (episodes, 400, 100, 14): got {p.shape}")
        check("pic" in d and d["pic"].shape == (*g.shape, 12, 16), "pic (the small pictures) is saved, shape (episodes, 400, 12, 16)")


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        main(folder)
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)
