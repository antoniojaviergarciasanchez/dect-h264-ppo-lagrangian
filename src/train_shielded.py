"""Reconstructed helpers used by train_budgeted.py and evaluate_budgeted.py.

The historical helper was absent from the source distribution. At reset,
this version repeats the first observation until real history is available.
"""

from __future__ import annotations

import numpy as np

from train import ROOT, load_config, seed_everything

__all__ = ["ROOT", "load_config", "seed_everything", "sequence_from_observation", "append_observation"]


def sequence_from_observation(observation: np.ndarray, history_length: int) -> np.ndarray:
    """Start an oldest-to-newest (history_length, features) FP32 sequence."""
    first = np.asarray(observation, dtype=np.float32)
    if first.ndim != 1 or first.size == 0:
        raise ValueError("observation must be a nonempty feature vector")
    if history_length < 1:
        raise ValueError("history_length must be positive")
    return np.repeat(first[None, :], history_length, axis=0)


def append_observation(history: np.ndarray, observation: np.ndarray) -> np.ndarray:
    """Return a new FP32 sequence with the oldest row replaced by a new sample."""
    history = np.asarray(history, dtype=np.float32)
    latest = np.asarray(observation, dtype=np.float32)
    if history.ndim != 2 or not history.size or latest.shape != history.shape[1:]:
        raise ValueError("expected a nonempty history and a matching observation vector")
    return np.concatenate((history[1:], latest[None, :]), axis=0)
