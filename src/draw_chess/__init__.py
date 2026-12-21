"""Draw-Chess: relentless draw-seeking & strict draw-forcing CPU chess engine."""

from draw_chess.encoding import (
    FLIP_HORIZONTAL,
    FLIP_VERTICAL,
    NO_TRANSFORM,
    POLICY_SIZE,
    TRANSPOSE,
    InputFormat,
    encode_batch,
    encode_board,
    move_to_policy_index,
)
from draw_chess.evaluator import (
    EvalResult,
    Evaluator,
    Lc0OnnxEvaluator,
    legal_move_priors,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "EvalResult",
    "Evaluator",
    "FLIP_HORIZONTAL",
    "FLIP_VERTICAL",
    "InputFormat",
    "Lc0OnnxEvaluator",
    "NO_TRANSFORM",
    "POLICY_SIZE",
    "TRANSPOSE",
    "encode_batch",
    "encode_board",
    "legal_move_priors",
    "move_to_policy_index",
]
