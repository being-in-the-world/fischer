"""Read games from a Lichess PGN file without loading the whole file.

A month of Lichess games is about 200 GB once decompressed, so everything here
works one line at a time. We only need what Lichess puts in its database
files: the game headers, the moves, and two kinds of comment after each move:

    1. e4 { [%eval 0.17] [%clk 0:03:00] } 1... e5 { [%eval 0.19] [%clk 0:03:00] }

[%eval] is the engine's evaluation after the move (only in about 6% of games).
[%clk] is the mover's time left after the move.
"""

import re

HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')

# One token at a time: a {comment}, a bracket for a side line, a $NAG, a result,
# a move number such as "12." or "12...", or anything else (a move).
TOKEN_RE = re.compile(
    r"\{[^}]*\}|\(|\)|\$\d+|1-0|0-1|1/2-1/2|\*|\d+\.(?:\.\.)?|[^\s{}()$]+"
)
MOVE_NUMBER_RE = re.compile(r"\d+\.(?:\.\.)?")
EVAL_RE = re.compile(r"\[%eval\s+([^\]\s]+)\]")
CLOCK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def read_games(lines):
    """Yield (headers, movetext) for each game in a stream of PGN lines."""
    headers = {}
    moves = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            # A header after moves, or a second [Event], means a new game has begun.
            if moves or (line.startswith("[Event ") and "Event" in headers):
                yield headers, " ".join(moves)
                headers, moves = {}, []
            match = HEADER_RE.match(line)
            if match:
                headers[match.group(1)] = match.group(2)
        else:
            moves.append(line)
    if headers or moves:
        yield headers, " ".join(moves)


def parse_movetext(movetext):
    """Split movetext into moves.

    Each move is a dict with:
      san    the move as written, e.g. "Nf3" or "Qxf7#"
      label  Lichess's own mark, e.g. "?!", "?", "??", or None
      eval   the raw eval string after the move, e.g. "0.35" or "#-2", or None
      clock  the mover's time left after the move, in seconds, or None
    Side lines in brackets are skipped; Lichess database games have none.
    """
    moves = []
    depth = 0
    for token in TOKEN_RE.findall(movetext):
        if token == "(":
            depth += 1
            continue
        if token == ")":
            depth = max(0, depth - 1)
            continue
        if depth:
            continue
        if token.startswith("{"):
            if moves:
                current = moves[-1]
                ev = EVAL_RE.search(token)
                if ev:
                    current["eval"] = ev.group(1)
                clk = CLOCK_RE.search(token)
                if clk:
                    h, m, s = clk.groups()
                    current["clock"] = int(h) * 3600 + int(m) * 60 + float(s)
            continue
        if token in RESULTS or token.startswith("$") or MOVE_NUMBER_RE.fullmatch(token):
            continue
        san = token.rstrip("!?")
        moves.append({"san": san, "label": token[len(san):] or None, "eval": None, "clock": None})
    return moves
