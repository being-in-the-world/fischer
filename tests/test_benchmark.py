"""Checks for the benchmark, using made-up data where the right answer is known."""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from fischer import benchmark


def true_chance(elo, es):
    """The made-up truth: stronger players and calmer positions produce more good moves,
    and in a lost position (expected score under 0.07) every move is good."""
    r, e = (elo - 1500) / 400, es - 0.5
    p = benchmark.sigmoid(1.2 + 0.5 * r + 0.3 * e - 2.0 * e * e)
    return np.where(es < 0.07, 1.0, p)


def synthetic_moves(n=60_000, seed=1):
    rng = np.random.default_rng(seed)
    elo = rng.integers(800, 2600, n)
    es = rng.uniform(0.03, 0.97, n)
    good = rng.random(n) < true_chance(elo, es)
    # Turn "good" back into a loss so the data looks like fischer.parse output.
    loss = np.where(good, rng.uniform(-0.01, 0.04, n), rng.uniform(0.06, 0.6, n))
    return pd.DataFrame({
        "game_id": [f"g{i // 40}" for i in range(n)],  # 40 moves per game
        "ply": np.tile(np.arange(1, 41), n // 40 + 1)[:n],
        "mover_elo": elo,
        "es_before": es,
        "loss": loss,
    })


class BenchmarkTests(unittest.TestCase):
    def test_recovers_known_chances(self):
        df = benchmark.prepare(synthetic_moves(), margin=0.05, min_ply=1, decided=0.97)
        w = benchmark.fit_logistic(benchmark.features(df), df["good"].to_numpy())
        # Compare fitted and true chances across ratings 800-2600, away from the sharp edge.
        elo, es = np.meshgrid(np.linspace(800, 2600, 19), np.linspace(0.15, 0.95, 17))
        grid = pd.DataFrame({"mover_elo": elo.ravel(), "es_before": es.ravel()})
        fitted = benchmark.sigmoid(benchmark.features(grid) @ w)
        gap = np.abs(fitted - true_chance(grid["mover_elo"].to_numpy(), grid["es_before"].to_numpy()))
        self.assertLess(gap.max(), 0.04)

    def test_follows_the_lost_position_edge(self):
        df = benchmark.prepare(synthetic_moves(), margin=0.05, min_ply=1, decided=0.97)
        w = benchmark.fit_logistic(benchmark.features(df), df["good"].to_numpy())
        lost = pd.DataFrame({"mover_elo": [1500.0], "es_before": [0.04]})
        self.assertGreater(benchmark.sigmoid(benchmark.features(lost) @ w)[0], 0.93)

    def test_beats_same_guess_and_is_calibrated(self):
        df = synthetic_moves()
        df = benchmark.prepare(df, margin=0.05, min_ply=9, decided=0.97)
        train, test = benchmark.split_by_game(df)
        self.assertTrue(set(train["game_id"]).isdisjoint(set(test["game_id"])))
        w = benchmark.fit_logistic(benchmark.features(train), train["good"].to_numpy())
        m = benchmark.evaluate(test, w, float(train["good"].mean()))
        self.assertLess(m["log_loss"], m["log_loss_same_guess"])
        self.assertLess(m["calibration_gap"], 0.03)

    def test_prepare_filters(self):
        df = pd.DataFrame({
            "game_id": ["a"] * 4, "ply": [3, 12, 12, 12], "mover_elo": [1500] * 4,
            "es_before": [0.5, 0.5, 0.99, np.nan], "loss": [0.0, 0.1, 0.0, 0.0],
        })
        out = benchmark.prepare(df, margin=0.05, min_ply=9, decided=0.97)
        self.assertEqual(len(out), 1)  # early move, decided position and missing eval dropped
        self.assertEqual(out["good"].iloc[0], 0.0)  # cost 0.10, more than the margin

    def test_command_line_fit_then_apply(self):
        df = synthetic_moves(n=8_000)
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "moves.csv")
            df.to_csv(data, index=False)
            out = os.path.join(tmp, "bench.json")
            benchmark.main(["--data", data, "--out", out])
            with open(out, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(len(saved["coefficients"]), len(benchmark.FEATURE_NAMES))
            benchmark.main(["--apply", out, "--data", data])


if __name__ == "__main__":
    unittest.main()
