"""Cox-Ross-Rubinstein binomial tree for European and American options.

This is a corrected, generalised version of the classic teaching tree. Two
bugs that appear in many naive implementations are fixed here:

1. The option type ('call' / 'put') is actually used, so puts are priced
   correctly rather than silently returning a call price.
2. The number of steps ``N`` is an explicit argument, not a module-level
   global, so the function is self-contained and reusable.

American exercise is handled by comparing the continuation value against the
intrinsic value at every node during the backward sweep.
"""
from __future__ import annotations

import numpy as np


def crr_price(S, K, T, r, sigma, N=500, q=0.0, option="call", american=False):
    """Price a European or American option on a recombining CRR tree.

    Parameters
    ----------
    S, K, T, r, sigma : floats
        Spot, strike, maturity (years), risk-free rate, volatility.
    N : int
        Number of time steps.
    q : float
        Continuous dividend / carry yield.
    option : {'call', 'put'}
    american : bool
        If True, allow early exercise.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'.")

    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            "Risk-neutral probability fell outside (0, 1) — the tree is "
            "arbitrage-inconsistent for these inputs (try more steps or check r, q, sigma)."
        )

    sign = 1.0 if option == "call" else -1.0

    # Terminal asset prices and payoffs (j = number of up-moves).
    j = np.arange(N + 1)
    S_T = S * u ** j * d ** (N - j)
    V = np.maximum(sign * (S_T - K), 0.0)

    # Backward induction.
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:i + 2] + (1.0 - p) * V[0:i + 1])
        if american:
            j = np.arange(i + 1)
            S_i = S * u ** j * d ** (i - j)
            V = np.maximum(V, np.maximum(sign * (S_i - K), 0.0))

    return float(V[0])


def convergence(S, K, T, r, sigma, q=0.0, option="call",
                n_min=5, n_max=400, step=1):
    """Return arrays (N, price) showing convergence of the European tree.

    Useful for plotting the tree price oscillating toward the Black-Scholes value.
    """
    Ns = np.arange(n_min, n_max + 1, step)
    prices = np.array([
        crr_price(S, K, T, r, sigma, N=int(n), q=q, option=option, american=False)
        for n in Ns
    ])
    return Ns, prices
