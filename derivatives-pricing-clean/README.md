# derivatives-pricing

A small, tested Python library of derivative-pricing models, with worked notebooks.
It covers equity options three ways (closed form, lattice, Monte Carlo) and
fixed-income short-rate models (Black-Derman-Toy and Ho-Lee) calibrated to a term
structure. Built as a study and portfolio project alongside the MSc Finance &
Economics at LSE, spanning the asset-pricing and fixed-income syllabus.

The emphasis is on getting the methodology right and proving it: every model is
cross-checked against an independent method and against no-arbitrage sanity
conditions in an automated test suite.

## Models

| Module | What it does |
| --- | --- |
| `pricing/black_scholes.py` | Black-Scholes-Merton prices, full Greeks (delta, gamma, vega, theta, rho), and implied volatility by Brent root-finding. |
| `pricing/binomial.py` | Cox-Ross-Rubinstein tree for European **and** American options, calls **and** puts, with a convergence helper. |
| `pricing/monte_carlo.py` | GBM Monte Carlo with antithetic variates, a control variate, standard errors and confidence intervals, plus pathwise delta/vega. |
| `pricing/short_rate.py` | Black-Derman-Toy and Ho-Lee short-rate lattices calibrated to a zero curve by forward induction; bonds and bond options priced by backward induction. |

## Results at a glance

The three equity-option methods agree to a few basis points, and the binomial
tree converges to the closed form as the number of steps grows:

![Binomial convergence to Black-Scholes](docs/convergence.png)

For a one-year at-the-money call (spot 100, strike 100, r = 5%, vol = 20%):

| Method | Call price |
| --- | --- |
| Black-Scholes-Merton | 10.4506 |
| Binomial (2000 steps) | 10.4496 |
| Monte Carlo (500k paths) | 10.4349 ± 0.0079 |

On the rates side, the short-rate lattice is calibrated so that it reprices the
input zero curve **to machine precision** (max error ~1e-15), after which other
instruments are priced consistently on the same tree:

![Calibrated BDT short-rate lattice](docs/bdt_tree.png)

## Mathematical background

**Risk-neutral pricing.** A European claim is worth its discounted expected
payoff under the risk-neutral measure,

```
V_0 = e^{-rT} E^Q[ payoff(S_T) ],   S_T = S_0 exp((r - q - 0.5 σ²)T + σ√T Z)
```

The Black-Scholes formula, the binomial tree, and Monte Carlo are three ways of
evaluating that expectation.

**Short-rate lattice.** Rates evolve on a recombining binomial tree with
risk-neutral probabilities of 1/2. Black-Derman-Toy uses a lognormal rate,
`r(i,j) = U_i · exp(2σ√Δt · j)` (rates stay positive); Ho-Lee uses a normal rate,
`r(i,j) = a_i + σ√Δt·(2j − i)`. The level (`U_i` or `a_i`) at each step is the free
parameter.

**Calibration by forward induction.** Using Arrow-Debreu state prices `Q(i,j)`
(the value today of \$1 paid only at node `(i,j)`), the level at step `m` is solved so
that the model reprices the next market discount factor:

```
Σ_j Q(m,j) / (1 + r(m,j)·Δt) = P_market(m+1)
```

State prices are then rolled forward and the next level is solved, and so on.

**Valuation by backward induction.** Any security is rolled back through the
lattice one period at a time:

```
V(i,j) = 1/(1 + r(i,j)Δt) · [ 0.5·V(i+1,j+1) + 0.5·V(i+1,j) ]
```

## A note on correctness

Notebook 2 contrasts the calibrated lattice with a common broken short-rate
"bond pricer" that (a) discounts a single node's rate over the whole horizon
(`face / (1+r)^n`) and (b) sums probability-weighted node values across every
maturity. That approach returns a value several times the face for a zero-coupon
bond — impossible, since a zero with positive rates trades below par. The test
suite enforces the opposite: a calibrated zero must price below face, and the
lattice must reprice the input curve. Backward induction and calibration are the
two things that make a short-rate engine valid.

## Repository structure

```
derivatives-pricing/
├── pricing/
│   ├── black_scholes.py
│   ├── binomial.py
│   ├── monte_carlo.py
│   └── short_rate.py
├── notebooks/
│   ├── 01_equity_options.ipynb
│   └── 02_short_rate_models.ipynb
├── tests/
│   └── test_pricing.py
├── docs/                      # figures used in this README
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/<your-username>/derivatives-pricing.git
cd derivatives-pricing
pip install -r requirements.txt

# run the tests
pytest -q

# open the notebooks
jupyter lab notebooks/
```

Minimal usage:

```python
from pricing import black_scholes as bs, binomial as bn, monte_carlo as mc

bs.price(100, 100, 1.0, 0.05, 0.20, option="call")          # 10.4506
bn.crr_price(100, 100, 1.0, 0.05, 0.20, N=1000, option="put", american=True)
mc.mc_price(100, 100, 1.0, 0.05, 0.20, option="call", n_paths=200_000)["price"]
```

```python
import numpy as np
from pricing import short_rate as sr

dt, n, sigma = 0.5, 10, 0.15
zero_rates = 0.03 + 0.01 * (1 - np.exp(-0.5 * np.arange(n + 1) * dt))
P = sr.zero_rates_to_discount_factors(zero_rates, dt)
rates, _ = sr.calibrate_tree(P, dt, sigma, kind="BDT")
sr.price_zcb(rates, dt, maturity_step=n, face=1000.0)        # below par, reprices the curve
```

## Tests

`pytest -q` runs twelve checks, including put-call parity, implied-vol round-trip,
binomial→Black-Scholes convergence for calls and puts, the American-put early-exercise
premium, Monte Carlo agreement within standard error, exact curve repricing for both
short-rate models, and the zero-below-face condition.

## References

- Hull, *Options, Futures, and Other Derivatives*.
- Cox, Ross & Rubinstein (1979), *Option Pricing: A Simplified Approach*.
- Black, Derman & Toy (1990), *A One-Factor Model of Interest Rates*.
- Glasserman, *Monte Carlo Methods in Financial Engineering*.

## License

MIT — see `LICENSE`.
