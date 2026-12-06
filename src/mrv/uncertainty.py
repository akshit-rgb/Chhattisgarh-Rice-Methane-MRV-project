"""Seeded Monte Carlo parameter uncertainty propagation (F-02 / F-10).

This module propagates documented uncertainty in emission factors, scaling factors,
inundation duration, and rice area via Monte Carlo sampling. It is strictly an
uncertainty-budget calculation, never a validation of model accuracy.
"""

from __future__ import annotations

import numpy as np


def propagate_seasonal_uncertainty(
    ef_daily_mean: float,
    inundation_days: float,
    rice_area_ha: float,
    n_draws: int = 5000,
    seed: int = 42,
    ef_ci_low: float = 0.58,
    ef_ci_high: float = 1.26,
    ef_ref: float = 0.85,
    area_rel_sd: float = 0.10,
    inund_rel_sd: float = 0.12,
) -> dict[str, float]:
    """Propagate parameter uncertainty for one block-season via seeded Monte Carlo."""
    if ef_daily_mean < 0 or inundation_days < 0 or rice_area_ha < 0:
        raise ValueError("Inputs to uncertainty propagation must be non-negative")
    rng = np.random.default_rng(seed)

    # Approximate lognormal sigma from IPCC 2019 Refinement 95% bounds [0.58, 1.26] around 0.85
    sigma_ef = float(np.log(ef_ci_high / ef_ci_low) / (2.0 * 1.96))
    ef_mult = rng.lognormal(mean=0.0, sigma=sigma_ef, size=n_draws)
    ef_draws = ef_daily_mean * (ef_mult / np.mean(ef_mult))

    inund_draws = np.clip(
        rng.normal(
            loc=inundation_days, scale=max(inundation_days * inund_rel_sd, 1e-6), size=n_draws
        ),
        0.0,
        180.0,
    )
    area_draws = np.maximum(
        rng.normal(loc=rice_area_ha, scale=max(rice_area_ha * area_rel_sd, 1e-6), size=n_draws),
        0.0,
    )

    tonnes_draws = (ef_draws * inund_draws * area_draws) / 1000.0
    return {
        "mean_tonnes": float(np.mean(tonnes_draws)),
        "sd_tonnes": float(np.std(tonnes_draws, ddof=1)),
        "ci95_low_tonnes": float(np.percentile(tonnes_draws, 2.5)),
        "ci95_high_tonnes": float(np.percentile(tonnes_draws, 97.5)),
        "ef_ref_used": float(ef_ref),
    }
