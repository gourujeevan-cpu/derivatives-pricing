"""Monte Carlo pricing of European options under geometric Brownian motion.

Includes two standard variance-reduction techniques — antithetic variates and
a control variate (the discounted terminal asset price, whose expectation is
known exactly) — and reports the Monte Carlo standard error and a 95%
confidence interval so the estimate comes with an honest error bar.
"""
from __future__ import annotations

import numpy as np


def mc_price(S, K, T, r, sigma, q=0.0, option="call", n_paths=200_000,
             antithetic=True, control_variate=True, seed=None):
    """Monte Carlo price of a European option.

    Returns
    -------
    dict with keys: price, stderr, ci95 (a (lo, hi) tuple), n_paths.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'.")

    rng = np.random.default_rng(seed)
    drift = (r - q - 0.5 * sigma ** 2) * T
    diffusion = sigma * np.sqrt(T)
    disc = np.exp(-r * T)

    if antithetic:
        m = n_paths // 2
        z = rng.standard_normal(m)
        z = np.concatenate([z, -z])
    else:
        z = rng.standard_normal(n_paths)

    S_T = S * np.exp(drift + diffusion * z)
    payoff = (np.maximum(S_T - K, 0.0) if option == "call"
              else np.maximum(K - S_T, 0.0))
    discounted = disc * payoff

    if control_variate:
        # Control: discounted terminal price has known mean S * exp(-q T).
        control = disc * S_T
        expected_control = S * np.exp(-q * T)
        cov = np.cov(discounted, control, ddof=1)
        beta = cov[0, 1] / cov[1, 1]
        adjusted = discounted - beta * (control - expected_control)
    else:
        adjusted = discounted

    price = adjusted.mean()
    stderr = adjusted.std(ddof=1) / np.sqrt(len(adjusted))
    return {
        "price": float(price),
        "stderr": float(stderr),
        "ci95": (float(price - 1.96 * stderr), float(price + 1.96 * stderr)),
        "n_paths": len(adjusted),
    }


def mc_delta_vega(S, K, T, r, sigma, q=0.0, option="call",
                  n_paths=200_000, seed=None):
    """Pathwise-derivative estimates of delta and vega for a European option.

    The pathwise method differentiates the discounted payoff with respect to
    the parameter before taking the expectation; it is unbiased for the
    (Lipschitz) call and put payoffs.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'.")

    rng = np.random.default_rng(seed)
    drift = (r - q - 0.5 * sigma ** 2) * T
    diffusion = sigma * np.sqrt(T)
    disc = np.exp(-r * T)

    z = rng.standard_normal(n_paths)
    S_T = S * np.exp(drift + diffusion * z)
    in_money = (S_T > K) if option == "call" else (S_T < K)
    indicator = in_money.astype(float)
    sign = 1.0 if option == "call" else -1.0

    # dS_T/dS = S_T / S ; dS_T/dsigma = S_T * (sqrt(T) z - sigma T)
    delta = disc * sign * indicator * (S_T / S)
    vega = disc * sign * indicator * S_T * (np.sqrt(T) * z - sigma * T)
    return {"delta": float(delta.mean()), "vega": float(vega.mean())}
