"""Validation and safe persistence for extracted sequences."""

from pathlib import Path
import numpy as np

from errors import InvalidSequenceError


def validate_sequence(sequence: np.ndarray, sequence_length: int = 30, feature_size: int = 258) -> None:
    if not isinstance(sequence, np.ndarray):
        raise InvalidSequenceError(f"Expected numpy.ndarray, received {type(sequence).__name__}")
    if sequence.shape != (sequence_length, feature_size):
        raise InvalidSequenceError(f"Expected shape {(sequence_length, feature_size)}, received {sequence.shape}")
    if sequence.dtype != np.float32:
        raise InvalidSequenceError(f"Expected dtype float32, received {sequence.dtype}")
    if np.isnan(sequence).any():
        raise InvalidSequenceError("Sequence contains NaN values")
    if np.isinf(sequence).any():
        raise InvalidSequenceError("Sequence contains infinite values")


def save_validated_sequence(path: Path, sequence: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    try:
        validate_sequence(sequence)
        np.save(temporary, sequence, allow_pickle=False)
        saved = np.load(temporary, allow_pickle=False)
        validate_sequence(saved)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise
