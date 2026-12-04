"""PSI edge cases for the drift monitor."""

import numpy as np

from churn_platform.monitor.drift import _psi


def test_psi_counts_values_beyond_baseline_range():
    """Current values outside the baseline min/max must raise PSI, not be dropped."""
    rng = np.random.default_rng(0)
    baseline = rng.uniform(0, 1, 5_000)
    inside = rng.uniform(0, 1, 5_000)
    # Half the current sample lies above the baseline maximum.
    beyond = np.concatenate([rng.uniform(0, 1, 2_500), rng.uniform(2, 3, 2_500)])
    assert _psi(baseline, inside) < 0.01
    assert _psi(baseline, beyond) > 0.25
