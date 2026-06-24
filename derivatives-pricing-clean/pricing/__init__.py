"""A compact, tested library of derivative-pricing models.

Modules
-------
black_scholes : Black-Scholes-Merton analytic prices, Greeks, implied vol.
binomial      : Cox-Ross-Rubinstein tree (European/American, call/put).
monte_carlo   : Monte Carlo with variance reduction and standard errors.
short_rate    : Calibrated BDT and Ho-Lee short-rate lattices.
"""
from . import black_scholes, binomial, monte_carlo, short_rate

__all__ = ["black_scholes", "binomial", "monte_carlo", "short_rate"]
__version__ = "0.1.0"
