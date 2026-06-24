"""Tests that cross-validate the pricing models and enforce no-arbitrage sanity.

Run with:  pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pricing import black_scholes as bs
from pricing import binomial as bn
from pricing import monte_carlo as mc
from pricing import short_rate as sr


# Common European-option parameters.
S, K, T, R, SIGMA, Q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0


# --------------------------------------------------------------------------- #
# Black-Scholes
# --------------------------------------------------------------------------- #
def test_put_call_parity():
    c = bs.price(S, K, T, R, SIGMA, Q, "call")
    p = bs.price(S, K, T, R, SIGMA, Q, "put")
    lhs = c - p
    rhs = S * np.exp(-Q * T) - K * np.exp(-R * T)
    assert lhs == pytest.approx(rhs, abs=1e-10)


def test_implied_vol_roundtrip():
    px = bs.price(S, K, T, R, SIGMA, Q, "call")
    iv = bs.implied_vol(px, S, K, T, R, Q, "call")
    assert iv == pytest.approx(SIGMA, abs=1e-6)


def test_vega_matches_bump():
    g = bs.greeks(S, K, T, R, SIGMA, Q, "call")
    h = 1e-4
    bump = (bs.price(S, K, T, R, SIGMA + h, Q, "call")
            - bs.price(S, K, T, R, SIGMA - h, Q, "call")) / (2 * h)
    assert g["vega"] == pytest.approx(bump, rel=1e-4)


# --------------------------------------------------------------------------- #
# Binomial
# --------------------------------------------------------------------------- #
def test_binomial_converges_to_bs():
    for opt in ("call", "put"):
        tree = bn.crr_price(S, K, T, R, SIGMA, N=2000, q=Q, option=opt)
        closed = bs.price(S, K, T, R, SIGMA, Q, opt)
        assert tree == pytest.approx(closed, abs=2e-2)


def test_american_call_equals_european_without_dividends():
    # With no dividends an American call is never exercised early.
    eu = bn.crr_price(S, K, T, R, SIGMA, N=1000, q=0.0, option="call", american=False)
    am = bn.crr_price(S, K, T, R, SIGMA, N=1000, q=0.0, option="call", american=True)
    assert am == pytest.approx(eu, abs=1e-6)


def test_american_put_premium_is_positive():
    eu = bn.crr_price(S, K, T, R, SIGMA, N=1000, option="put", american=False)
    am = bn.crr_price(S, K, T, R, SIGMA, N=1000, option="put", american=True)
    assert am > eu


def test_option_type_actually_used():
    # Regression test for the classic bug: call and put must differ.
    c = bn.crr_price(S, K, T, R, SIGMA, N=200, option="call")
    p = bn.crr_price(S, K, T, R, SIGMA, N=200, option="put")
    assert abs(c - p) > 1.0


# --------------------------------------------------------------------------- #
# Monte Carlo
# --------------------------------------------------------------------------- #
def test_mc_matches_bs_within_error():
    closed = bs.price(S, K, T, R, SIGMA, Q, "call")
    res = mc.mc_price(S, K, T, R, SIGMA, Q, "call", n_paths=400_000, seed=7)
    assert abs(res["price"] - closed) < 5 * res["stderr"]


# --------------------------------------------------------------------------- #
# Short-rate models
# --------------------------------------------------------------------------- #
def _sample_curve(dt, n):
    # Gently upward-sloping continuously-compounded zero curve.
    k = np.arange(n + 1)
    zr = 0.03 + 0.01 * (1.0 - np.exp(-0.5 * k * dt))
    return sr.zero_rates_to_discount_factors(zr, dt)


@pytest.mark.parametrize("kind", ["BDT", "HoLee"])
def test_calibration_reprices_curve(kind):
    dt, n, sigma = 0.5, 10, 0.15
    P = _sample_curve(dt, n)
    rates, _ = sr.calibrate_tree(P, dt, sigma, kind=kind)
    model = sr.implied_discount_factors(rates, dt, n)
    assert np.allclose(model, P[1:], atol=1e-8)


def test_zero_coupon_bond_is_below_face():
    # The check the broken model failed: a zero must be worth less than face.
    dt, n, sigma = 0.5, 10, 0.15
    P = _sample_curve(dt, n)
    rates, _ = sr.calibrate_tree(P, dt, sigma, kind="BDT")
    price = sr.price_zcb(rates, dt, maturity_step=n, face=1000.0)
    assert 0.0 < price < 1000.0


def test_naive_approach_is_visibly_wrong():
    # Documents the failure mode: the naive "price" exceeds face value.
    bad = sr.naive_incorrect_zcb(r0=0.05, u=1.1, d=0.9, p=0.5, n=3, face=1000.0)
    assert bad > 1000.0
