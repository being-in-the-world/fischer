"""The benchmark: guess whether a player finds a good move from evaluation and rating alone.

This is the bar for the week-3 checkpoint. If our findability model can't
predict better than this on a month of games it has never seen, findability
adds nothing and we stop.

A "good move" is one that costs less than --margin of expected score
(default 0.05, the line between Chess.com's "good" and "inaccuracy").

  # Fit on one month (holds back 20% of games to test on) and save the result.
  python -m fischer.benchmark --data data/2026-10.parquet --out results/benchmark-2026-10.json

  # Week 3: score the saved benchmark on a different month.
  python -m fischer.benchmark --apply results/benchmark-2026-10.json --data data/2026-11.parquet
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# The evaluation enters as a bendable line: a straight part plus a bend at each knot.
# This lets the benchmark follow sharp effects, such as a lost position where no
# move can lose much more, so every move there counts as good.
KNOTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FEATURE_NAMES = ["intercept", "r", "r^2", "es"] + [f"es>{k}" for k in KNOTS] + ["r*e", "r*e^2"]
NEEDED_COLUMNS = ["game_id", "ply", "mover_elo", "es_before", "loss"]
RATING_BANDS = [(0, 1200), (1200, 1600), (1600, 2000), (2000, 4000)]


def load(path):
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path, columns=NEEDED_COLUMNS)
    return pd.read_csv(path, usecols=NEEDED_COLUMNS)


def prepare(df, margin, min_ply, decided):
    """Keep the moves we judge, and add the target column 'good' (1 or 0)."""
    df = df.dropna(subset=["es_before", "loss", "mover_elo"])
    df = df[df["ply"] >= min_ply]
    # Skip positions already decided: almost any move keeps a won game won.
    df = df[(df["es_before"] >= 1 - decided) & (df["es_before"] <= decided)]
    df = df.assign(good=(df["loss"] < margin).astype(np.float64))
    return df


def features(df):
    """Only rating and evaluation, on comfortable scales."""
    r = (df["mover_elo"].to_numpy(np.float64) - 1500) / 400
    es = df["es_before"].to_numpy(np.float64)
    e = es - 0.5
    bends = [np.maximum(0.0, es - k) for k in KNOTS]
    return np.column_stack([np.ones_like(r), r, r * r, es, *bends, r * e, r * e * e])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X, y, l2=1e-3, max_iter=50, tol=1e-9):
    """Logistic regression by Newton's method, with a small penalty to keep it stable."""
    w = np.zeros(X.shape[1])
    penalty = l2 * np.eye(X.shape[1])
    penalty[0, 0] = 0  # don't shrink the intercept
    for _ in range(max_iter):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) + penalty @ w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < tol:
            break
    return w


def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(y, p, bins=10):
    """Do stated chances come true? For each band of predictions, the share that did."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    table, gap = [], 0.0
    for b in range(bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        predicted, observed = float(p[mask].mean()), float(y[mask].mean())
        gap += n * abs(predicted - observed)
        table.append({"from": round(edges[b], 2), "to": round(edges[b + 1], 2), "moves": n,
                      "predicted": round(predicted, 4), "observed": round(observed, 4)})
    return table, gap / len(y)


def evaluate(df, w, base_rate):
    """Score the benchmark against the simplest guess: the same chance for every move."""
    y = df["good"].to_numpy()
    p = sigmoid(features(df) @ w)
    base = np.full_like(y, base_rate)
    ll, ll_base = log_loss(y, p), log_loss(y, base)
    table, ece = calibration(y, p)
    by_band = []
    elo = df["mover_elo"].to_numpy()
    for lo, hi in RATING_BANDS:
        m = (elo >= lo) & (elo < hi)
        if m.sum() == 0:
            continue
        by_band.append({"ratings": f"{lo}-{hi - 1}", "moves": int(m.sum()),
                        "good_move_rate": round(float(y[m].mean()), 4),
                        "log_loss": round(log_loss(y[m], p[m]), 4),
                        "log_loss_same_guess": round(log_loss(y[m], base[m]), 4)})
    return {
        "moves": int(len(y)),
        "good_move_rate": round(float(y.mean()), 4),
        "log_loss": round(ll, 5),
        "log_loss_same_guess": round(ll_base, 5),
        "improvement_over_same_guess": round(1 - ll / ll_base, 4) if ll_base > 0 else None,
        "brier": round(float(np.mean((p - y) ** 2)), 5),
        "calibration_gap": round(ece, 4),
        "calibration": table,
        "by_rating": by_band,
    }


def split_by_game(df, test_share=0.2):
    """Hold back whole games, so no game is in both halves."""
    h = pd.util.hash_pandas_object(df["game_id"].astype(str), index=False).to_numpy()
    test = (h % 1000) < int(test_share * 1000)
    return df[~test], df[test]


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def print_report(title, m):
    print(f"\n{title}")
    print(f"  moves judged:            {m['moves']:,}")
    print(f"  good moves:              {m['good_move_rate']:.1%}")
    print(f"  log loss, benchmark:     {m['log_loss']:.4f}  (lower is better)")
    print(f"  log loss, same guess:    {m['log_loss_same_guess']:.4f}")
    if m["improvement_over_same_guess"] is not None:
        print(f"  improvement:             {m['improvement_over_same_guess']:.1%}")
    print(f"  calibration gap:         {m['calibration_gap']:.4f}  (0 = stated chances come true exactly)")
    print("  by rating:")
    for b in m["by_rating"]:
        print(f"    {b['ratings']:>10}  {b['moves']:>10,} moves  good {b['good_move_rate']:.1%}  "
              f"log loss {b['log_loss']:.4f} vs {b['log_loss_same_guess']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="move rows from fischer.parse (.parquet or .csv[.gz])")
    ap.add_argument("--out", help="where to save the fitted benchmark and its scores (.json)")
    ap.add_argument("--apply", help="a saved benchmark .json to score on --data instead of fitting")
    ap.add_argument("--margin", type=float, default=0.05, help="a good move costs less than this")
    ap.add_argument("--min-ply", type=int, default=9, help="skip the first moves of each game")
    ap.add_argument("--decided", type=float, default=0.97, help="skip positions above this expected score")
    ap.add_argument("--max-train", type=int, default=3_000_000, help="fit on at most this many moves")
    args = ap.parse_args(argv)

    if args.apply:
        with open(args.apply, encoding="utf-8") as fh:
            saved = json.load(fh)
        s = saved["settings"]
        df = prepare(load(args.data), s["margin"], s["min_ply"], s["decided"])
        w = np.array(saved["coefficients"])
        m = evaluate(df, w, saved["train_good_move_rate"])
        print_report(f"Benchmark from {args.apply} scored on {args.data}", m)
        if args.out:
            save_json(args.out, {"applied": args.apply, "data": args.data, "test": m})
        return

    df = prepare(load(args.data), args.margin, args.min_ply, args.decided)
    train, test = split_by_game(df)
    if len(train) > args.max_train:
        train = train.sample(n=args.max_train, random_state=0)
    w = fit_logistic(features(train), train["good"].to_numpy())
    base_rate = float(train["good"].mean())
    m_train, m_test = evaluate(train, w, base_rate), evaluate(test, w, base_rate)
    print_report("Fit on (80% of games)", m_train)
    print_report("Held-back games (20%)", m_test)
    if args.out:
        save_json(args.out, {
            "data": args.data,
            "settings": {"margin": args.margin, "min_ply": args.min_ply, "decided": args.decided},
            "features": FEATURE_NAMES,
            "coefficients": [float(x) for x in w],
            "train_good_move_rate": base_rate,
            "train": m_train,
            "test": m_test,
        })
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
