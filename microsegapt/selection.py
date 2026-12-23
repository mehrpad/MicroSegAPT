"""Declared balanced validation selection criterion."""
import numpy as np

def balanced_score(evaluation):
    values = [v[m] for v in evaluation['domains'].values() for m in ('average_precision', 'f1') if v.get(m) is not None]
    return len(values) / sum((1 / max(v, 1e-08) for v in values))
