"""Turn a Lichess month into one row per move.

Examples (run from the project folder):

  # Quick look: stream the first 2,000 games that have engine evaluations
  # straight from Lichess, without downloading the month first.
  python -m fischer.parse --source https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst --out data/sample.csv.gz --max-games 2000

  # The real run, from a downloaded file.
  python -m fischer.parse --source data/lichess_db_standard_rated_2026-10.pgn.zst --out data/2026-10.parquet --max-games 200000
"""

import argparse
import io
import sys
import time
import urllib.request

from .extract import game_rows
from .pgn import read_games
from .writers import RowWriter

USER_AGENT = "fischer-week1/0.1"


def open_text(source):
    """Open a .pgn or .pgn.zst file, or an http(s) URL to one, as text lines."""
    if source.startswith(("http://", "https://")):
        raw = urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": USER_AGENT}))
    else:
        raw = open(source, "rb")
    if source.endswith(".zst"):
        try:
            import zstandard
        except ImportError as exc:
            raise SystemExit("Reading .zst files needs zstandard: pip install zstandard") from exc
        dctx = zstandard.ZstdDecompressor()
        try:
            raw = dctx.stream_reader(raw, read_across_frames=True)
        except TypeError:  # older zstandard
            raw = dctx.stream_reader(raw)
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="a .pgn or .pgn.zst file, or a URL to one")
    ap.add_argument("--out", required=True, help="output file: .parquet, .csv or .csv.gz")
    ap.add_argument("--max-games", type=int, default=200_000, help="stop after keeping this many games (0 = no limit)")
    ap.add_argument("--speeds", default="bullet,blitz,rapid,classical", help="comma-separated speeds to keep")
    ap.add_argument("--all-games", action="store_true", help="also keep games without engine evaluations")
    ap.add_argument("--fen", action="store_true", help="store each position (needs python-chess; slower)")
    args = ap.parse_args(argv)

    speeds = set(args.speeds.split(","))
    scanned = kept = 0
    started = time.time()
    with open_text(args.source) as lines, RowWriter(args.out) as writer:
        for headers, movetext in read_games(lines):
            scanned += 1
            rows = game_rows(headers, movetext, with_fen=args.fen, require_evals=not args.all_games)
            if rows and rows[0]["speed"] in speeds:
                writer.write(rows)
                kept += 1
                if args.max_games and kept >= args.max_games:
                    break
            if scanned % 100_000 == 0:
                rate = scanned / max(1e-9, time.time() - started)
                print(f"scanned {scanned:,} games, kept {kept:,} ({rate:,.0f} games/s)", file=sys.stderr)
    print(
        f"Done: scanned {scanned:,} games, kept {kept:,}, wrote {writer.rows_written:,} move rows to {args.out} "
        f"in {time.time() - started:,.0f} s"
    )


if __name__ == "__main__":
    main()
