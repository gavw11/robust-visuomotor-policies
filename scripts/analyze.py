import pandas as pd

from stats import holm, mcnemar_exact, wilson

KEYS = ["stage", "seed", "mode", "kind", "duration"]


def split(df, a, b):
    x = df[df["mode"] == a].set_index("episode")["success"]
    y = df[df["mode"] == b].set_index("episode")["success"]
    x, y = x.align(y, join="inner")
    return int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())


def test(name, stage, seed, duration, a, b, only_a, only_b):
    return dict(test=name, stage=stage, seed=seed, duration=duration, a=a, b=b,
                only_a=only_a, only_b=only_b, p=mcnemar_exact(only_a, only_b))


def main():
    eps = pd.read_csv("results/episodes.csv")
    summary = eps.groupby(KEYS)["success"].agg(["sum", "count"]).reset_index()
    summary["rate"] = summary["sum"] / summary["count"]
    bounds = [wilson(k, n) for k, n in zip(summary["sum"], summary["count"])]
    summary["low"] = [lo for lo, _ in bounds]
    summary["high"] = [hi for _, hi in bounds]
    summary.to_csv("results/summary.csv", index=False)

    blank = eps[eps["kind"] == "blank"]
    head = blank[blank["stage"] == "headline"]
    curve = blank[blank["stage"] == "curve"]
    curve23 = blank[blank["stage"] == "curve23"]

    primary = []
    for d, g in head.groupby("duration"):
        per_seed = []
        for s, gs in g.groupby("seed"):
            only_a, only_b = split(gs, "median", "mean")
            per_seed.append((only_a, only_b))
            primary.append(test("primary", "headline", s, d, "median", "mean", only_a, only_b))
        row = test("primary", "headline", "pooled", d, "median", "mean",
                   sum(a for a, _ in per_seed), sum(b for _, b in per_seed))
        row["seeds_agree"] = all(a > b for a, b in per_seed) or all(a < b for a, b in per_seed)
        primary.append(row)

    secondary = []
    for d, g in curve.groupby("duration"):
        for m in ("median", "even", "chunk"):
            secondary.append(test("secondary", "curve", 1, d, m, "mean", *split(g, m, "mean")))
    for d, g in head.groupby("duration"):
        for m in ("even", "oracle"):
            per_seed = [split(gs, m, "mean") for _, gs in g.groupby("seed")]
            secondary.append(test("secondary", "headline", "pooled", d, m, "mean",
                                  sum(a for a, _ in per_seed), sum(b for _, b in per_seed)))
    if secondary:
        for row, p in zip(secondary, holm([r["p"] for r in secondary])):
            row["p_holm"] = float(p)

    followup = []
    for (s, d), g in curve23.groupby(["seed", "duration"]):
        for m in ("median", "even", "chunk"):
            followup.append(test("followup", "curve23", s, d, m, "mean", *split(g, m, "mean")))
    if followup:
        for row, p in zip(followup, holm([r["p"] for r in followup])):
            row["p_holm"] = float(p)

    tests = pd.DataFrame(primary + secondary + followup)
    tests.to_csv("results/tests.csv", index=False)
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))
    print()
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
