"""Turn one game into one row per move.

Each row describes a single decision: who moved, their rating, the time they
had, how good the position was before and after, and how much expected score
the move cost. Player names are not kept.
"""

from .evals import MATE_CP, expected_score, parse_eval
from .pgn import parse_movetext

# Column name and type for every row. The writers use this to build files.
COLUMNS = [
    ("game_id", "str"),         # the Lichess game id, e.g. "abcd1234"
    ("speed", "str"),           # bullet, blitz, rapid or classical
    ("base_s", "int"),          # starting time per player, seconds
    ("inc_s", "int"),           # seconds added per move
    ("eco", "str"),             # opening code, e.g. "C20"
    ("result", "str"),          # "1-0", "0-1" or "1/2-1/2"
    ("termination", "str"),     # "Normal", "Time forfeit", ...
    ("ply", "int"),             # 1 = White's first move, 2 = Black's first move, ...
    ("last_move", "bool"),      # the game's final move (Lichess doesn't mark these)
    ("mover", "str"),           # "w" or "b"
    ("mover_elo", "int"),
    ("opp_elo", "int"),
    ("mover_score", "float"),   # the mover's final result: 1, 0.5 or 0
    ("san", "str"),             # the move played
    ("lichess_label", "str"),   # "?!", "?", "??" when Lichess marked the move
    ("clock_before_s", "float"),  # the mover's time left when choosing the move
    ("clock_after_s", "float"),
    ("time_spent_s", "float"),
    ("eval_before_cp", "int"),  # White's view, capped at +/-1000
    ("eval_after_cp", "int"),
    ("mate_before", "bool"),
    ("mate_after", "bool"),
    ("es_before", "float"),     # the mover's expected score before the move, 0..1
    ("es_after", "float"),      # ... and after it
    ("loss", "float"),          # es_before - es_after: what the move cost
    ("fen_before", "str"),      # the position before the move (only with --fen)
]
COLUMN_NAMES = [name for name, _ in COLUMNS]

RESULT_SCORES = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}


def parse_time_control(tc):
    """'180+2' -> (180, 2). Correspondence ('-') or anything odd -> (None, None)."""
    try:
        base, inc = tc.split("+")
        return int(base), int(inc)
    except (AttributeError, ValueError):
        return None, None


def speed_of(base, inc):
    """Lichess's speed categories, from the estimated game length base + 40 x increment."""
    estimate = base + 40 * inc
    if estimate <= 29:
        return "ultraBullet"
    if estimate <= 179:
        return "bullet"
    if estimate <= 479:
        return "blitz"
    if estimate <= 1499:
        return "rapid"
    return "classical"


def game_rows(headers, movetext, with_fen=False, require_evals=True):
    """Return a list of row dicts for one game, or [] if we skip the game.

    We skip games without numeric ratings, correspondence games, and (by
    default) games without engine evaluations.
    """
    try:
        white_elo = int(headers["WhiteElo"])
        black_elo = int(headers["BlackElo"])
    except (KeyError, ValueError):
        return []
    base, inc = parse_time_control(headers.get("TimeControl"))
    if base is None:
        return []

    moves = parse_movetext(movetext)
    if not moves:
        return []
    if require_evals and not any(m["eval"] is not None for m in moves):
        return []

    board = None
    if with_fen:
        import chess  # python-chess; only needed for positions

        board = chess.Board()

    result = headers.get("Result")
    scores = RESULT_SCORES.get(result)
    game_id = headers.get("Site", "").rsplit("/", 1)[-1]
    common = {
        "game_id": game_id,
        "speed": speed_of(base, inc),
        "base_s": base,
        "inc_s": inc,
        "eco": headers.get("ECO"),
        "result": result,
        "termination": headers.get("Termination"),
    }

    last_clock = {True: float(base), False: float(base)}
    prev_cp, prev_mate = None, False
    rows = []
    for i, move in enumerate(moves):
        white = i % 2 == 0

        if move["san"].endswith("#"):
            # Checkmate: the mover has won. Lichess writes "#0" here, which doesn't say
            # who won, or sometimes nothing, so we never read the eval on a mating move.
            cp_after, mate_after = (MATE_CP if white else -MATE_CP), True
        elif move["eval"] is not None:
            cp_after, mate_after = parse_eval(move["eval"])
        else:
            cp_after, mate_after = None, False

        es_before = expected_score(prev_cp, white) if prev_cp is not None else None
        es_after = expected_score(cp_after, white) if cp_after is not None else None
        loss = es_before - es_after if es_before is not None and es_after is not None else None

        clock_before = last_clock[white]
        clock_after = move["clock"]
        time_spent = None
        if clock_after is not None:
            # Lichess starts the clocks only after both first moves, so those take no time.
            if i >= 2:
                time_spent = max(0.0, clock_before - clock_after + inc)
            last_clock[white] = clock_after

        fen = None
        if board is not None:
            fen = board.fen()
            try:
                board.push_san(move["san"])
            except ValueError:
                break  # an unreadable move: keep what we have for this game

        row = dict(common)
        row.update(
            ply=i + 1,
            last_move=i == len(moves) - 1,
            mover="w" if white else "b",
            mover_elo=white_elo if white else black_elo,
            opp_elo=black_elo if white else white_elo,
            mover_score=None if scores is None else scores[0 if white else 1],
            san=move["san"],
            lichess_label=move["label"],
            clock_before_s=clock_before if clock_after is not None else None,
            clock_after_s=clock_after,
            time_spent_s=time_spent,
            eval_before_cp=prev_cp,
            eval_after_cp=cp_after,
            mate_before=prev_mate,
            mate_after=mate_after,
            es_before=es_before,
            es_after=es_after,
            loss=loss,
            fen_before=fen,
        )
        rows.append(row)
        prev_cp, prev_mate = cp_after, mate_after
    return rows
