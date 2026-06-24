"""Black-Scholes-Merton analytic pricing, Greeks, and implied volatility.

Conventions
-----------
- ``r`` (risk-free) and ``q`` (continuous dividend / carry) are continuously
  compounded annual rates.
- ``sigma`` is the annualised volatility, ``T`` the time to maturity in years.
- ``option`` is ``"call"`` or ``"put"``.

All formulas are for European options on a single underlying following
geometric Brownian motion.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def _d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, r, sigma, q = (float(x) for x in (S, K, T, r, sigma, q))
    if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        raise ValueError("S, K, T and sigma must all be positive.")
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol
    d2 = d1 - vol
    return d1, d2


def price(S, K, T, r, sigma, q=0.0, option="call"):
    """Black-Scholes-Merton price of a European option."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
    if option == "call":
        return S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    if option == "put":
        return K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'.")


def greeks(S, K, T, r, sigma, q=0.0, option="call"):
    """First-order Greeks (and gamma) in standard market units.

    Returns a dict with delta, gamma, vega (per 1.00 vol), theta (per year),
    and rho (per 1.00 rate).
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r, disc_q = np.exp(-r * T), np.exp(-q * T)
    pdf = norm.pdf(d1)
    sqrtT = np.sqrt(T)

    gamma = disc_q * pdf / (S * sigma * sqrtT)
    vega = S * disc_q * pdf * sqrtT
    if option == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (-S * disc_q * pdf * sigma / (2 * sqrtT)
                 - r * K * disc_r * norm.cdf(d2)
                 + q * S * disc_q * norm.cdf(d1))
        rho = K * T * disc_r * norm.cdf(d2)
    elif option == "put":
        delta = -disc_q * norm.cdf(-d1)
        theta = (-S * disc_q * pdf * sigma / (2 * sqrtT)
                 + r * K * disc_r * norm.cdf(-d2)
                 - q * S * disc_q * norm.cdf(-d1))
        rho = -K * T * disc_r * norm.cdf(-d2)
    else:
        raise ValueError("option must be 'call' or 'put'.")

    return {"delta": delta, "gamma": gamma, "vega": vega,
            "theta": theta, "rho": rho}


def implied_vol(target_price, S, K, T, r, q=0.0, option="call",
                lo=1e-6, hi=5.0):
    """Recover Black-Scholes implied volatility from a market price by Brent root-finding."""
    intrinsic = (max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
                 if option == "call"
                 else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0))
    if target_price < intrinsic - 1e-12:
        raise ValueError("Target price is below intrinsic value; no implied vol exists.")

    def f(sig):
        return price(S, K, T, r, sig, q, option) - target_price

    return brentq(f, lo, hi, xtol=1e-10)
