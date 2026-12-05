"""Checks for reading PGN and turning moves into rows. Run: python -m unittest -v"""

import math
import os
import tempfile
import unittest

from fischer.evals import expected_score, parse_eval, win_chance
from fischer.extract import COLUMN_NAMES, game_rows, speed_of
from fischer.pgn import parse_movetext, read_games
from fischer.writers import RowWriter

SAMPLE = os.path.join(os.path.dirname(__file__), "data", "sample.pgn")


def sample_games():
    with open(SAMPLE, encoding="utf-8") as fh:
        return list(read_games(fh))


class EvalTests(unittest.TestCase):
    def test_parse_eval(self):
        self.assertEqual(parse_eval("0.35"), (35, False))
        self.assertEqual(parse_eval("-1.2"), (-120, False))
        self.assertEqual(parse_eval("25.4"), (1000, False))  # capped
        self.assertEqual(parse_eval("#3"), (1000, True))
        self.assertEqual(parse_eval("#-2"), (-1000, True))

    def test_win_chance_matches_lichess_formula(self):
        self.assertAlmostEqual(win_chance(0), 0.5)
        # 50 + 50 * (2 / (1 + exp(-0.00368208 * 100)) - 1), as a share
        expected = (50 + 50 * (2 / (1 + math.exp(-0.368208)) - 1)) / 100
        self.assertAlmostEqual(win_chance(100), expected)
        self.assertAlmostEqual(win_chance(100) + win_chance(-100), 1.0)

    def test_expected_score_is_from_the_movers_side(self):
        self.assertAlmostEqual(expected_score(150, True) + expected_score(150, False), 1.0)
        self.assertGreater(expected_score(150, True), 0.5)


class PgnTests(unittest.TestCase):
    def test_reads_every_game(self):
        games = sample_games()
        self.assertEqual(len(games), 4)
        self.assertEqual(games[0][0]["Site"], "https://lichess.org/sample01")
        self.assertEqual(games[2][0]["TimeControl"], "60+0")

    def test_moves_labels_evals_clocks(self):
        moves = parse_movetext(sample_games()[0][1])
        self.assertEqual([m["san"] for m in moves], ["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"])
        self.assertEqual(moves[5]["label"], "??")
        self.assertEqual(moves[5]["eval"], "#1")
        self.assertEqual(moves[6]["eval"], "#0")  # what Lichess writes after checkmate
        self.assertEqual(moves[2]["clock"], 178.0)

    def test_side_lines_and_nags_are_ignored(self):
        moves = parse_movetext("1. e4 $1 (1. d4 d5) 1... e5 { [%clk 0:01:00] } 2. Nf3 1-0")
        self.assertEqual([m["san"] for m in moves], ["e4", "e5", "Nf3"])
        self.assertEqual(moves[1]["clock"], 60.0)


class RowTests(unittest.TestCase):
    def test_speeds(self):
        self.assertEqual(speed_of(15, 0), "ultraBullet")
        self.assertEqual(speed_of(60, 0), "bullet")
        self.assertEqual(speed_of(180, 2), "blitz")
        self.assertEqual(speed_of(600, 0), "rapid")
        self.assertEqual(speed_of(1800, 20), "classical")

    def test_blunder_row(self):
        rows = game_rows(*sample_games()[0])
        self.assertEqual(len(rows), 7)
        r = rows[5]  # 3... Nf6??
        self.assertEqual((r["ply"], r["mover"], r["mover_elo"], r["opp_elo"]), (6, "b", 1480, 1500))
        self.assertEqual(r["mover_score"], 0.0)
        self.assertEqual(r["speed"], "blitz")
        self.assertEqual(r["game_id"], "sample01")
        # Black's clock went from 177 s to 170 s with a 2 s increment: 9 s spent.
        self.assertEqual(r["clock_before_s"], 177.0)
        self.assertEqual(r["time_spent_s"], 9.0)
        # Before: -0.4 for White, so Black is a little better. After: mate for White.
        self.assertAlmostEqual(r["es_before"], 1 - win_chance(-40))
        self.assertAlmostEqual(r["es_after"], 1 - win_chance(1000))
        self.assertGreater(r["loss"], 0.4)
        self.assertTrue(r["mate_after"])

    def test_first_move_has_no_before_eval(self):
        r = game_rows(*sample_games()[0])[0]
        self.assertIsNone(r["es_before"])
        self.assertIsNone(r["loss"])
        self.assertEqual(r["clock_before_s"], 180.0)
        self.assertIsNone(r["time_spent_s"])  # clocks start after both first moves

    def test_checkmate_with_hash_zero_counts_as_won(self):
        rows = game_rows(*sample_games()[0])
        last = rows[-1]  # 4. Qxf7# { [%eval #0] }
        self.assertEqual(last["mover"], "w")
        self.assertEqual(last["eval_after_cp"], 1000)
        self.assertAlmostEqual(last["loss"], 0.0)
        self.assertTrue(last["last_move"])
        self.assertFalse(rows[-2]["last_move"])

    def test_checkmate_without_eval_counts_as_won(self):
        rows = game_rows(*sample_games()[2])
        last = rows[-1]  # 2... Qh4# with no eval
        self.assertEqual(last["mover"], "b")
        self.assertEqual(last["eval_after_cp"], -1000)
        self.assertAlmostEqual(last["loss"], 0.0)
        self.assertEqual(rows[0]["lichess_label"], "?!")

    def test_skips(self):
        games = sample_games()
        self.assertEqual(game_rows(*games[1]), [])  # no engine evaluations
        self.assertEqual(len(game_rows(*games[1], require_evals=False)), 4)
        self.assertEqual(game_rows(*games[3]), [])  # correspondence

    def test_rows_have_every_column(self):
        for row in game_rows(*sample_games()[0]):
            self.assertEqual(list(row), COLUMN_NAMES)


class WriterTests(unittest.TestCase):
    def test_csv_gz_round_trip(self):
        import pandas as pd

        rows = game_rows(*sample_games()[0]) + game_rows(*sample_games()[2])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rows.csv.gz")
            with RowWriter(path) as w:
                w.write(rows)
            df = pd.read_csv(path)
        self.assertEqual(len(df), len(rows))
        self.assertEqual(list(df.columns), COLUMN_NAMES)


if __name__ == "__main__":
    unittest.main()
