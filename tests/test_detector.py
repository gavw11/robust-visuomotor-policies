"""Checks scripts/detector.py (Module 24). No solutions are in this file.

    python -m pytest tests/test_detector.py -q                 # everything
    python -m pytest tests/test_detector.py -q -k frames       # stage 1
    python -m pytest tests/test_detector.py -q -k "simple or jump"   # stage 3
    python -m pytest tests/test_detector.py -q -k scores       # stage 4
    python -m pytest tests/test_detector.py -q -k plan         # stage 5

The plan tests don't care which design you chose. They only check things every design must do.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
det = pytest.importorskip("detector", reason="Create scripts/detector.py first.")

N, H, D = 3, 100, 14


def need(name):
    if not hasattr(det, name):
        pytest.skip(f"write {name} in scripts/detector.py first")
    return getattr(det, name)


# ------------------------------------------------------------ stage 1: the two new glitches
def test_freeze_frames():
    f = need("freeze_frames")
    img, held = torch.rand(3, 3, 4, 5), torch.rand(3, 3, 4, 5)
    keep = img.clone()
    out = f(img, torch.tensor([True, False, True]), held)
    assert torch.equal(img, keep), "freeze_frames must not change img itself"
    assert torch.equal(out[0], held[0]) and torch.equal(out[2], held[2]), "frozen episodes must show the held picture"
    assert torch.equal(out[1], img[1]), "episodes that aren't frozen must be unchanged"


def test_block_frames():
    f = need("block_frames")
    img = torch.rand(3, 3, 8, 12)
    keep = img.clone()
    out = f(img, torch.tensor([True, False, True]))
    outside = torch.ones(8, 12, dtype=torch.bool)
    outside[2:6, 3:9] = False
    assert torch.equal(img, keep), "block_frames must not change img itself"
    for i in (0, 2):
        assert torch.all(out[i][:, 2:6, 3:9] == 0.5), "the middle box must be 0.5: rows H//4 to 3H//4, columns W//4 to 3W//4"
        assert torch.equal(out[i][:, outside], img[i][:, outside]), "pixels outside the box must be unchanged"
    assert torch.equal(out[1], img[1]), "episodes that aren't blocked must be unchanged"


# ------------------------------------------------------------ stage 3: the simple detector
def test_simple_image_stats():
    f = need("image_stats")
    img = torch.rand(3, 3, 8, 8)
    img[0] = 0.0
    prev = img.clone()
    prev[2] = torch.rand(3, 8, 8)
    bright, change = f(img, prev)
    assert tuple(bright.shape) == (3,) and tuple(change.shape) == (3,), "return two tensors with one number per episode"
    assert bright[0] == 0 and bright[1] > 0.1, "bright is the average pixel value of each episode's picture"
    assert change[1] == 0 and change[2] > 0.01, "change is the average absolute difference from prev"
    _, first = f(img, None)
    assert torch.all(first == 1), "with no previous picture (prev is None), change must be 1 for every episode"


def test_simple_flag():
    f = need("simple_flag")
    got = f(torch.tensor([0.0, 0.4, 0.4]), torch.tensor([0.02, 0.0, 0.02]))
    assert got.dtype == torch.bool, "return a True/False tensor"
    assert got.tolist() == [True, True, False], "flag a black picture, flag an identical picture, leave a normal one alone"


# ------------------------------------------------------------ stage 3: the tougher pixel check
def _pics(*values):
    """One small picture per episode, each a single flat brightness."""
    return torch.tensor(values, dtype=torch.float32)[:, None, None].expand(-1, 12, 16).clone()


def test_jump_small():
    f = need("small")
    img = torch.zeros(2, 3, 24, 32)
    img[1, 0, :2, :2] = 0.9
    out = f(img)
    assert tuple(out.shape) == (2, 12, 16), f"return one 12 x 16 gray picture per episode, got {tuple(out.shape)}"
    assert torch.all(out[0] == 0), "episodes must stay separate"
    assert abs(out[1, 0, 0] - 0.3) < 1e-6 and torch.all(out[1, 1:] == 0), "average the 3 colors, then average each block of pixels"


def test_jump_first_step():
    f = need("jump_step")
    pic = _pics(0.3, 0.5)
    score, flag, trusted = f(pic, torch.full((2, 12, 16), float("nan")), torch.tensor([False, False]))
    assert score.tolist() == [0, 0] and flag.tolist() == [False, False], "with no trusted picture yet (all NaN), the score is 0 and nothing is flagged"
    assert torch.equal(trusted, pic), "a picture that isn't flagged becomes the trusted one"


def test_jump_stays_on_until_the_view_is_back():
    f = need("jump_step")
    no = torch.tensor([False, False])
    trusted, flags = torch.full((2, 12, 16), float("nan")), []
    for v in [0.3, 0.3, 0.8, 0.8, 0.8, 0.3, 0.3]:          # episode 0 changes and changes back, episode 1 never does
        score, flag, trusted = f(_pics(v, 0.3), trusted, no)
        flags.append(flag.tolist())
    got = [a for a, _ in flags]
    assert got == [False, False, True, True, True, False, False], f"flag the WHOLE time the picture is different, and stop when it's back. Yours: {got}"
    assert not any(b for _, b in flags), "changing episode 0 must not flag episode 1"


def test_jump_includes_simple_and_survives_a_black_start():
    f = need("jump_step")
    trusted, flags = torch.full((1, 12, 16), float("nan")), []
    for v, simple in [(0.0, True), (0.0, True), (0.3, False), (0.3, False)]:
        score, flag, trusted = f(_pics(v), trusted, torch.tensor([simple]))
        flags.append(flag.item())
    assert flags[:2] == [True, True], "anything the simple check flags must be flagged here too"
    assert flags[2:] == [False, False], "a flagged picture must never become the trusted one, or the healthy camera gets flagged afterwards"


# ------------------------------------------------------------ stage 4: scoring a detector
def test_scores_live_steps():
    f = need("live_steps")
    reward = np.array([[0, 2, 4, 0, 0], [0, 1, 2, 2, 2]])
    want = [[True, True, True, False, False], [True] * 5]
    got = np.asarray(f(reward))
    assert got.tolist() == want, "live = up to and including the first step with reward 4; every step if it never gets there"


def test_scores_detector_scores():
    f = need("detector_scores")
    pred = np.array([[1, 1, 0, 0, 1], [0, 0, 0, 0, 0]], dtype=bool)
    true = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=bool)
    s = f(pred, true)
    assert abs(s["precision"] - 2 / 3) < 1e-9, "precision = flagged steps that were really glitched / all flagged steps"
    assert abs(s["recall"] - 2 / 3) < 1e-9, "recall = glitched steps that were flagged / all glitched steps"
    assert abs(s["false_alarm_rate"] - 1 / 7) < 1e-9, "false alarm rate = clean steps flagged / all clean steps"
    s = f(np.zeros((2, 4), bool), np.zeros((2, 4), bool))
    assert all(v == 0 for v in s.values()), "when a bottom number is 0, return 0, not NaN"


def test_scores_glitch_delays():
    f = need("glitch_delays")
    true = np.array([[0, 1, 1, 1, 0], [0, 1, 1, 1, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=bool)
    pred = np.array([[0, 0, 0, 1, 0], [1, 0, 0, 0, 1], [1, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=bool)
    got = np.asarray(f(pred, true), float)
    assert len(got) == 3, "one number per episode that has a glitch; skip episodes with none"
    assert got[0] == 2 and got[2] == 0, "delay = first flag during the glitch minus the glitch's first step"
    assert np.isnan(got[1]), "a glitch never flagged while it was on is a miss: return NaN"


# ------------------------------------------------------------ stage 5: your plan detector
def _smooth_plans(k, t0=0):
    """k plans that agree perfectly: all copied from one moving path, each starting one step later."""
    t = torch.arange(t0, t0 + k + H, dtype=torch.float32)
    path = torch.stack([torch.sin(t / 15 + j) * (1 + 0.2 * j) for j in range(D)], dim=-1)
    ep = torch.tensor([1.0, 0.7, -0.5])[:, None, None]
    return [path[q:q + H][None] * ep for q in range(k)]


def _none(k):
    return torch.zeros(k - 1, N, dtype=torch.bool)


def test_plan_score_shape_and_first_step():
    f = need("plan_score")
    for k in (1, 2, 5, 100):
        s = f(_smooth_plans(k), _none(k))
        assert tuple(s.shape) == (N,), f"with {k} plans: return one number per episode, shape ({N},), got {tuple(s.shape)}"
        assert torch.isfinite(s).all(), f"with {k} plans: the score must be a normal number, not NaN or infinity"
    assert torch.all(f(_smooth_plans(1), _none(1)) == 0), "with only the new plan there's nothing to compare: return 0"


def test_plan_score_lines_up_the_same_moment():
    f = need("plan_score")
    for k in (2, 10, 100):
        plans = _smooth_plans(k)
        same = f(plans, _none(k))
        jumped = f(plans[:-1] + [plans[-1] + 1.0], _none(k))
        assert torch.all(jumped > 0), "a new plan that jumps away from every older plan must score above 0"
        assert torch.all(same < 0.02 * jumped), (
            f"with {k} plans that agree perfectly about every moment, the score should be about 0. Yours is {same.tolist()}. "
            "You're probably comparing different moments: a plan made a steps ago has its guess for now at index a.")


def test_plan_score_episodes_are_separate():
    f = need("plan_score")
    plans = _smooth_plans(20)
    other = [p.clone() for p in plans]
    other[-1][1] += 3.0
    a, b = f(plans, _none(20)), f(other, _none(20))
    assert torch.allclose(a[[0, 2]], b[[0, 2]]), "changing episode 1 must not change the scores of episodes 0 and 2"


def test_plan_score_all_older_plans_flagged():
    f = need("plan_score")
    s = f(_smooth_plans(10), torch.ones(9, N, dtype=torch.bool))
    assert torch.isfinite(s).all(), "when every older plan is flagged, still return a normal number (decide what it should be)"


def test_plan_score_leaves_inputs_alone():
    f = need("plan_score")
    plans, flags = _smooth_plans(10), _none(10)
    keep = [p.clone() for p in plans]
    f(plans, flags)
    assert len(plans) == 10 and all(torch.equal(a, b) for a, b in zip(plans, keep)), "plan_score must not change the saved plans"
    assert not flags.any(), "plan_score must not change the flags it was given"


def test_plan_flag():
    f = need("plan_flag")
    out = f(torch.zeros(1, N))
    assert out.dtype == torch.bool and tuple(out.shape) == (N,), "return True/False per episode for the newest step"
    assert not any(f(torch.zeros(t, N)).any() for t in (1, 2, 50)), "scores of 0 must never be flagged"
    s = torch.zeros(60, N)
    s[40:, 1] = 1e6
    ever = torch.stack([f(s[:t]) for t in range(1, 61)]).any(0)
    assert ever.tolist() == [False, True, False], "20 huge scores in a row in episode 1 must raise a flag there, and nowhere else"
