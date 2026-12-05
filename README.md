# Project Fischer: week 1

Fischer is BluTech's codename for a chess tool that shows players which of their mistakes were avoidable at their rating. This folder holds the week-1 code.

## What week 1 does

1. **Download one month of games** from the Lichess open database. The games are public domain and include ratings and clock times. About 6% of them also carry the engine's evaluation after every move.
2. **Turn each game into rows, one per move.** Each row says who moved, their rating, how much time they had, how good the position was before and after, and how much the move cost. Player names are not kept.
3. **Fit the benchmark.** This is a simple formula that guesses whether a player finds a good move using only two things: the engine's evaluation and the player's rating. By week 3 our findability model has to beat it on a month of games it has never seen, or we stop.

Week 1 is finished when the data is loaded and the benchmark has a score.

## Words used here

- **Expected score:** the mover's winning chance from 0 to 1, worked out from the engine's evaluation with the formula Lichess publishes.
- **Loss:** how much expected score a move gave away. Chess.com calls a loss of 0.20 or more a blunder.
- **Good move:** a move whose loss is under 0.05. You can change this with `--margin`.
- **Log loss:** the usual score for predictions of yes or no. Lower is better. We compare the benchmark against the "same guess" for every move, which is just the overall share of good moves.
- **Calibration gap:** how far stated chances are from what actually happened. If the benchmark says 80%, about 80% of those moves should be good. 0 means perfect.

## Setup (once)

Python 3.12 is already on this machine. Install the packages:

```
python -m pip install -r requirements.txt
```

Then check that everything works. This doesn't need a download:

```
python -m unittest -v
```

## Step 1: a quick look, with no big download

This streams games straight from Lichess and stops after the first 2,000 games that have evaluations:

```
python -m fischer.parse --source https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst --out data/sample.csv.gz --max-games 2000
python -m fischer.benchmark --data data/sample.csv.gz
```

## Step 2: the real run

Game files are big, so we keep them outside the repo, in a `fischer-data` folder next to it. Each month is about 31 GB; leave room for about 70 GB for two months plus the move rows.

Download a whole month. If the download stops, run the command again to carry on where it left off.

```
python -m fischer.download --month 2026-10 --dest ..\fischer-data
```

Turn it into move rows. The default keeps 200,000 games with evaluations (roughly 13 million moves). Use `--max-games 0` for every one.

```
python -m fischer.parse --source ..\fischer-data\lichess_db_standard_rated_2026-10.pgn.zst --out ..\fischer-data\2026-10.parquet
```

Fit and score the benchmark. It holds back 20% of games to test on, then saves the result.

```
python -m fischer.benchmark --data ..\fischer-data\2026-10.parquet --out results/benchmark-2026-10.json
```

## Week 3: the checkpoint

Download and parse November the same way, then score the saved benchmark on it:

```
python -m fischer.benchmark --apply results/benchmark-2026-10.json --data ..\fischer-data\2026-11.parquet
```

Our model has to do better on that month than the benchmark does.

## Files

| File | What it does |
|---|---|
| `fischer/download.py` | Downloads a month from Lichess, resumes if interrupted, checks the file |
| `fischer/pgn.py` | Reads games one line at a time, so the 200 GB file never sits in memory |
| `fischer/evals.py` | Turns engine evaluations into expected scores |
| `fischer/extract.py` | Turns one game into one row per move |
| `fischer/writers.py` | Saves rows as Parquet, or CSV for a quick look |
| `fischer/parse.py` | The command that runs reading, extracting and saving |
| `fischer/benchmark.py` | Fits and scores the benchmark |
| `tests/` | Checks, using a small hand-written sample in Lichess's format |

## Hardware

Week 1 runs on any of our machines and needs no graphics card. From week 2, Maia-2 runs on the GTX 1080 on the server or the RTX 3050 on the development machine.
