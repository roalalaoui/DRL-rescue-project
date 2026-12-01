"""Small helpers shared by all scripts."""
import csv
import hashlib
import os
import random
import time

import numpy as np
import torch


def set_seed(seed):
    """Make python / numpy / torch random numbers reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)          # small networks: 1 thread is fastest


def state_dict_hash(state_dict):
    """SHA-256 of all weights. Used to PROVE the DQN weights do not change during evaluation."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode())
        h.update(state_dict[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


class CSVLogger:
    """Append rows (dicts) to a CSV file; writes the header on the first row."""

    def __init__(self, path):
        self.path, self._writer, self._file = path, None, None

    def log(self, row):
        if self._writer is None:
            self._file = open(self.path, "w", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        if self._file:
            self._file.close()


def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


def moving_average(x, window):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    window = max(1, min(window, len(x)))
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, x[0]), x])
    return np.convolve(padded, kernel, mode="valid")


def wilson_ci(successes, n, z=1.96):
    """95% Wilson confidence interval for a success rate (works well even at 0% / 100%)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def step_repeat(env, action, k):
    """Apply the SAME action for up to k environment steps (action repeat).
    Returns obs, summed reward, terminated, truncated, last info, number of raw steps used."""
    total, used = 0.0, 0
    for _ in range(k):
        obs, r, term, trunc, info = env.step(action)
        total += r
        used += 1
        if term or trunc:
            break
    return obs, total, term, trunc, info, used
