"""Turn Lichess engine evaluations into expected scores.

Lichess writes each evaluation from White's point of view, either in pawns
("0.35", "-1.2") or as a forced mate ("#3" means White mates in 3, "#-2" means
Black mates in 2). We convert to centipawns (hundredths of a pawn), then to a
winning chance with the formula Lichess publishes at lichess.org/page/accuracy.

Expected score here means the mover's winning chance from 0 to 1. It is the
same scale Chess.com uses to label moves: losing 0.20 or more is a blunder.
"""

import math

# Lichess caps evaluations at ten pawns, and we count a forced mate as that cap.
CP_CAP = 1000
MATE_CP = CP_CAP

# The constant in Lichess's winning-chance formula.
LICHESS_K = 0.00368208


def parse_eval(text):
    """Read a Lichess eval string. Returns (centipawns from White's view, is_mate).

    '0.35' -> (35, False); '-1.2' -> (-120, False); '#3' -> (1000, True); '#-2' -> (-1000, True)

    Lichess writes '#0' after a checkmate, which doesn't say who won. Callers must
    handle mating moves themselves (extract.game_rows does, from the '#' in the move).
    """
    text = text.strip()
    if text.startswith("#"):
        moves_to_mate = int(text[1:])
        return (MATE_CP if moves_to_mate > 0 else -MATE_CP), True
    cp = round(float(text) * 100)
    return max(-CP_CAP, min(CP_CAP, cp)), False


def win_chance(cp):
    """White's winning chance from 0 to 1 for an evaluation in centipawns."""
    cp = max(-CP_CAP, min(CP_CAP, cp))
    return 0.5 + 0.5 * (2 / (1 + math.exp(-LICHESS_K * cp)) - 1)


def expected_score(cp, mover_is_white):
    """The mover's expected score from 0 to 1, given an evaluation from White's view."""
    w = win_chance(cp)
    return w if mover_is_white else 1 - w
