"""Calibrated binomial short-rate models: Black-Derman-Toy and Ho-Lee.

What this module does differently from a naive short-rate tree
--------------------------------------------------------------
A short-rate lattice is only useful once it is *calibrated* so that the
zero-coupon bonds it produces match the observed term structure. Here the
lattice is calibrated by **forward induction** on Arrow-Debreu (state) prices:
at each step the rate level is solved so that the model reprices the next
market discount factor exactly. Securities are then valued by **backward
induction** on the lattice.

Two things a correct implementation must respect, and that a common broken
version gets wrong:

* You discount **one period at a time** along the tree (backward induction).
  Discounting a single node's short rate over the whole horizon
  (``face / (1 + r)**n``) is not a valid bond price.
* A bond's value is a single number obtained at the root, not a sum of node
  values across every maturity. Summing node prices over all time steps can
  easily produce a "price" several times the face value.

Conventions
-----------
* Risk-neutral up/down probabilities are 1/2 (the standard BDT convention).
* One-period discounting uses simple compounding: ``d = 1 / (1 + r * dt)``.
* A single short-rate volatility ``sigma`` is assumed for clarity; extending to
  a term structure of volatilities only changes the per-step spacing.
* The input is the set of market discount factors ``P(0, k*dt)`` for
  ``k = 0..n`` (with ``P[0] = 1``). Helpers below convert zero rates to
  discount factors.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


# --------------------------------------------------------------------------- #
# Curve helpers
# --------------------------------------------------------------------------- #
def zero_rates_to_discount_factors(zero_rates, dt):
    """Convert continuously-compounded zero rates on a grid to discount factors.

    ``zero_rates[k]`` is the zero rate for maturity ``k*dt`` (k = 0..n); the
    k=0 entry is ignored. Returns an array ``P`` with ``P[0] = 1``.
    """
    zr = np.asarray(zero_rates, dtype=float)
    k = np.arange(len(zr))
    P = np.exp(-zr * k * dt)
    P[0] = 1.0
    return P


def _rate_function(kind, sigma, dt):
    """Return r(base, i, j): the short rate at node (i, j) given a step level ``base``.

    j counts up-moves (0..i). With a constant volatility the multiplicative
    (BDT) or additive (Ho-Lee) spacing between adjacent nodes is constant.
    """
    spacing = sigma * np.sqrt(dt)
    k = kind.upper().replace("-", "").replace(" ", "")
    if k == "BDT":               # lognormal short rate
        return lambda base, i, j: base * np.exp(2.0 * spacing * j)
    if k in ("HOLEE", "HL"):     # normal short rate
        return lambda base, i, j: base + spacing * (2.0 * j - i)
    raise ValueError("kind must be 'BDT' or 'HoLee'.")


# --------------------------------------------------------------------------- #
# Calibration (forward induction on state prices)
# --------------------------------------------------------------------------- #
def calibrate_tree(discount_factors, dt, sigma, kind="BDT"):
    """Calibrate a short-rate lattice to a discount-factor curve.

    Parameters
    ----------
    discount_factors : array-like
        ``P(0, k*dt)`` for k = 0..n, with ``P[0] = 1``.
    dt : float
        Step length in years.
    sigma : float
        Short-rate volatility.
    kind : {'BDT', 'HoLee'}

    Returns
    -------
    rates : list of np.ndarray
        ``rates[i]`` holds the short rates at the i+1 nodes of step i, for
        i = 0..n-1 (rates at the final level are never needed for pricing).
    state_prices : list of np.ndarray
        Arrow-Debreu prices ``Q[i]`` for each node, returned for inspection.
    """
    P = np.asarray(discount_factors, dtype=float)
    n = len(P) - 1
    rfn = _rate_function(kind, sigma, dt)
    is_bdt = kind.upper().replace("-", "").replace(" ", "") == "BDT"

    rates: list[np.ndarray] = []
    Q = np.array([1.0])              # state prices at step 0
    state_prices = [Q.copy()]

    for m in range(n):
        j = np.arange(len(Q))
        target = P[m + 1]

        def f(base):
            r = rfn(base, m, j)
            return np.sum(Q / (1.0 + r * dt)) - target

        # Bracket the (monotone) root. f is decreasing in ``base``.
        if is_bdt:
            lo, hi = 1e-9, 1.0
        else:
            lo, hi = (-1.0 / dt) + sigma * np.sqrt(dt) * m + 1e-6, 1.0 / dt
        # Expand the upper bound if necessary.
        f_lo = f(lo)
        for _ in range(60):
            if f_lo * f(hi) <= 0:
                break
            hi *= 2.0
        base_m = brentq(f, lo, hi, xtol=1e-14)

        r_m = rfn(base_m, m, j)
        rates.append(r_m)

        # Advance state prices to step m+1.
        disc = 1.0 / (1.0 + r_m * dt)
        Q_next = np.zeros(m + 2)
        Q_next[:-1] += 0.5 * Q * disc      # down-moves: (m, k) -> (m+1, k)
        Q_next[1:] += 0.5 * Q * disc       # up-moves:   (m, k) -> (m+1, k+1)
        Q = Q_next
        state_prices.append(Q.copy())

    return rates, state_prices


# --------------------------------------------------------------------------- #
# Valuation (backward induction)
# --------------------------------------------------------------------------- #
def zcb_lattice(rates, dt, maturity_step, face=1.0):
    """Full value lattice of a zero-coupon bond, by backward induction."""
    M = maturity_step
    lattice: list = [None] * (M + 1)
    V = np.full(M + 1, float(face))
    lattice[M] = V
    for i in range(M - 1, -1, -1):
        disc = 1.0 / (1.0 + rates[i] * dt)
        V = disc * 0.5 * (V[1:i + 2] + V[0:i + 1])
        lattice[i] = V
    return lattice


def price_zcb(rates, dt, maturity_step, face=1.0):
    """Present value of a zero-coupon bond maturing at ``maturity_step``."""
    return float(zcb_lattice(rates, dt, maturity_step, face)[0][0])


def price_coupon_bond(rates, dt, maturity_step, coupon, face=1.0):
    """Present value of a bond paying ``coupon`` at steps 1..M and ``face`` at M."""
    M = maturity_step
    V = np.full(M + 1, float(face + coupon))      # maturity: face + final coupon
    for i in range(M - 1, -1, -1):
        disc = 1.0 / (1.0 + rates[i] * dt)
        V = disc * 0.5 * (V[1:i + 2] + V[0:i + 1])
        if i >= 1:
            V = V + coupon
    return float(V[0])


def european_zcb_option(rates, dt, expiry_step, bond_maturity_step,
                        strike, face=1.0, option="call"):
    """European option to trade a zero-coupon bond at ``expiry_step``.

    The underlying is a zero maturing at ``bond_maturity_step`` (> expiry).
    Payoff at expiry is ``max(P - K, 0)`` for a call (``max(K - P, 0)`` for a put),
    where ``P`` is the bond's value at the expiry node; the payoff is then
    discounted back through the lattice.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'.")
    if expiry_step >= bond_maturity_step:
        raise ValueError("expiry_step must be strictly before bond_maturity_step.")

    lattice = zcb_lattice(rates, dt, bond_maturity_step, face)
    P_exp = lattice[expiry_step]
    V = (np.maximum(P_exp - strike, 0.0) if option == "call"
         else np.maximum(strike - P_exp, 0.0))
    for i in range(expiry_step - 1, -1, -1):
        disc = 1.0 / (1.0 + rates[i] * dt)
        V = disc * 0.5 * (V[1:i + 2] + V[0:i + 1])
    return float(V[0])


def implied_discount_factors(rates, dt, n):
    """Reprice the input curve from the calibrated tree (calibration check)."""
    return np.array([price_zcb(rates, dt, m) for m in range(1, n + 1)])


# --------------------------------------------------------------------------- #
# Illustration only: the broken approach, for contrast in the notebook
# --------------------------------------------------------------------------- #
def naive_incorrect_zcb(r0, u, d, p, n, face=1000.0):
    """Reproduce the flawed short-rate "bond price" for teaching contrast.

    This mirrors a common broken implementation: it builds a non-recombining
    rate tree, discounts each node's rate as a flat spot rate over its horizon
    (``face / (1 + r)**i``), then *sums* probability-weighted node values across
    every time step. The result is not a valid price — for a positive-rate
    curve it typically exceeds the face value, which is impossible for a zero.
    Provided only to demonstrate why backward induction and calibration matter.
    """
    import math

    r = [[r0]]
    for i in range(1, n + 1):
        row = []
        for jj in range(i + 1):
            if jj == 0:
                row.append(r[i - 1][0] * d)
            elif jj == i:
                row.append(r[i - 1][-1] * u)
            else:
                row.append(r[i - 1][jj - 1] * d)
        r.append(row)

    node_price = [[face / (1 + r[i][jj]) ** i for jj in range(i + 1)]
                  for i in range(n + 1)]

    pv = 0.0
    for i in range(n + 1):
        for jj in range(i + 1):
            coeff = math.comb(i, jj)
            pv += node_price[i][jj] * p ** jj * (1 - p) ** (i - jj) * coeff
    return pv
