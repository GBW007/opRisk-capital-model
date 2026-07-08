"""
compound_dist.py
================
Compound Poisson-LogNormal distribution for operational risk loss modeling.

THEORY
------
The aggregate annual loss S is a random sum:

    S = X_1 + X_2 + ... + X_N

where:
    N ~ Poisson(λ)           — frequency (number of loss events per year)
    X_i ~ LogNormal(μ, σ)   — individual loss severity (in EUR)

Key properties:
    E[S]  = λ × E[X]  = λ × exp(μ + σ²/2)           (expected loss)
    Var[S] = λ × E[X²] = λ × exp(2μ + 2σ²)           (variance)

There is no closed-form CDF for this distribution when σ is large, so we use
Monte Carlo simulation with n_simulations scenarios to estimate the full loss
distribution, including the 99.9th-percentile VaR required by Basel.

WHY POISSON-LOGNORMAL?
----------------------
- Poisson is the natural choice for rare, independent events (loss arrivals).
- LogNormal captures the empirically observed heavy right-tail of loss severities.
- The combination is the industry standard endorsed by ORX and the Basel
  Committee's Quantitative Impact Studies (QIS).
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


class PoissonLognormalModel:
    """
    Monte Carlo engine for a single (Business Line, Event Type) risk cell.

    Parameters
    ----------
    lambda_freq : float
        Poisson rate — expected number of loss events per year.
    mu_sev : float
        LogNormal location parameter (mean of log-loss in natural log space).
    sigma_sev : float
        LogNormal scale parameter (std of log-loss in natural log space).
    n_simulations : int
        Number of annual scenarios to simulate (default 500,000).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        lambda_freq: float,
        mu_sev: float,
        sigma_sev: float,
        n_simulations: int = 500_000,
        seed: int = 42,
    ):
        if lambda_freq < 0:
            raise ValueError("lambda_freq must be non-negative")
        if sigma_sev <= 0:
            raise ValueError("sigma_sev must be positive")

        self.lambda_freq   = lambda_freq
        self.mu_sev        = mu_sev
        self.sigma_sev     = sigma_sev
        self.n_simulations = n_simulations
        self.seed          = seed

        self._rng              = np.random.default_rng(seed)
        self._aggregate_losses = None   # populated on first call to simulate()

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def simulate(self) -> np.ndarray:
        """
        Run Monte Carlo simulation.

        Algorithm
        ---------
        For each of n_simulations annual scenarios:
          1. Draw N ~ Poisson(λ)  → number of loss events this year
          2. If N > 0: draw N severities from LogNormal(μ, σ) and sum them
          3. Record the aggregate annual loss

        Returns
        -------
        np.ndarray of shape (n_simulations,) — annual aggregate losses in EUR.
        """
        rng = self._rng

        # Draw all frequency counts at once (vectorised)
        n_events = rng.poisson(lam=self.lambda_freq, size=self.n_simulations)

        aggregate = np.zeros(self.n_simulations, dtype=np.float64)

        # Group by event count to batch severity draws — much faster than looping
        unique_counts = np.unique(n_events[n_events > 0])
        for n in unique_counts:
            idx = np.where(n_events == n)[0]
            # Draw a (len(idx) × n) matrix of severities and sum each row
            severities = rng.lognormal(
                mean=self.mu_sev, sigma=self.sigma_sev, size=(len(idx), n)
            )
            aggregate[idx] = severities.sum(axis=1)

        self._aggregate_losses = aggregate
        return aggregate

    # ------------------------------------------------------------------
    # Risk metrics
    # ------------------------------------------------------------------
    def var(self, confidence: float = 0.999) -> float:
        """
        Value-at-Risk at the given confidence level.

        Basel III/IV mandates 99.9% (one-in-a-thousand-year) for OpRisk capital.

        Parameters
        ----------
        confidence : float
            Quantile (0 < confidence < 1). Default 0.999.

        Returns
        -------
        float — VaR in EUR.
        """
        if self._aggregate_losses is None:
            self.simulate()
        return float(np.percentile(self._aggregate_losses, confidence * 100))

    def expected_loss(self) -> float:
        """
        Analytical expected annual loss: E[S] = λ · exp(μ + σ²/2).

        This equals the mean of the simulated distribution for large n_simulations.
        """
        return self.lambda_freq * np.exp(self.mu_sev + 0.5 * self.sigma_sev ** 2)

    def unexpected_loss(self, confidence: float = 0.999) -> float:
        """
        Unexpected Loss (UL) = VaR − EL.

        This is the capital buffer banks must hold; it covers losses above
        the expected (already priced into fees/provisions) up to the 99.9th pct.
        """
        return self.var(confidence) - self.expected_loss()

    def tail_expected_shortfall(self, confidence: float = 0.999) -> float:
        """
        Expected Shortfall (ES) / CVaR — average loss in the tail beyond VaR.

        ES gives a more conservative view than VaR for fat-tailed distributions.
        While Basel IV uses VaR for OpRisk capital, ES is used in FRTB (market risk).
        """
        if self._aggregate_losses is None:
            self.simulate()
        threshold = self.var(confidence)
        tail = self._aggregate_losses[self._aggregate_losses > threshold]
        return float(tail.mean()) if len(tail) > 0 else threshold

    def summary(self) -> dict:
        """Return a dict of key risk metrics."""
        return {
            "lambda (freq/yr)":        self.lambda_freq,
            "mu (log-mean severity)":  self.mu_sev,
            "sigma (log-std severity)": self.sigma_sev,
            "Expected Loss (EL)":      self.expected_loss(),
            "VaR 99.0%":               self.var(0.990),
            "VaR 99.9%":               self.var(0.999),
            "Unexpected Loss 99.9%":   self.unexpected_loss(0.999),
            "ES 99.9%":                self.tail_expected_shortfall(0.999),
        }

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    def plot_loss_distribution(self, confidence: float = 0.999,
                                title: str = "", ax=None):
        """
        Plot the simulated aggregate loss distribution with VaR annotation.

        Parameters
        ----------
        confidence : float
            VaR quantile to annotate (default 0.999).
        title : str
            Plot title suffix.
        ax : matplotlib.axes.Axes or None
            Pass an existing axes object to embed in a multi-panel figure.
        """
        if self._aggregate_losses is None:
            self.simulate()

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(10, 5))

        losses_m = self._aggregate_losses / 1e6   # convert to EUR millions for readability

        ax.hist(losses_m, bins=300, density=True, color="#4C72B0",
                alpha=0.7, label="Simulated annual losses")

        var_m = self.var(confidence) / 1e6
        el_m  = self.expected_loss()  / 1e6

        ax.axvline(var_m, color="crimson", linewidth=2,
                   label=f"VaR {confidence*100:.1f}% = €{var_m:,.1f}M")
        ax.axvline(el_m, color="orange", linewidth=1.5, linestyle="--",
                   label=f"Expected Loss = €{el_m:,.1f}M")

        ax.set_xlabel("Annual Aggregate Loss (EUR millions)")
        ax.set_ylabel("Density")
        ax.set_title(f"Compound Poisson-LogNormal Loss Distribution{': ' + title if title else ''}")
        ax.legend()
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"€{x:,.0f}M"))

        if created_fig:
            plt.tight_layout()
            return fig
        return ax


# ---------------------------------------------------------------------------
# Multi-cell aggregation
# ---------------------------------------------------------------------------

class AggregateRiskModel:
    """
    Combines multiple PoissonLognormalModel cells (one per BL × ET) and
    computes the 99.9th-percentile aggregate capital requirement.

    Assumptions
    -----------
    - Loss events across cells are *independent* (conservative; ignores
      diversification benefits that would require copula modelling).
    - This is the standard assumption used in Basel QIS submissions.

    For a more sophisticated model, a Gaussian or t-copula can be layered
    on top to capture cross-cell dependency (see future extension points).
    """

    def __init__(self, cell_models: list[PoissonLognormalModel], seed: int = 99):
        self.cell_models = cell_models
        self.seed        = seed
        self._portfolio_losses = None

    def simulate_portfolio(self, n_simulations: int = None) -> np.ndarray:
        """
        Simulate each cell independently and sum annual losses (independence).

        Returns
        -------
        np.ndarray — portfolio aggregate losses (n_simulations,).
        """
        # Derive n_simulations from the cell models if not explicitly set
        if n_simulations is None:
            n_simulations = self.cell_models[0].n_simulations if self.cell_models else 50_000

        portfolio = np.zeros(n_simulations)
        for model in self.cell_models:
            model.n_simulations = n_simulations
            model._rng = np.random.default_rng(model.seed)
            portfolio += model.simulate()

        self._portfolio_losses = portfolio
        return portfolio

    def portfolio_var(self, confidence: float = 0.999) -> float:
        """99.9th-percentile aggregate VaR across all cells."""
        if self._portfolio_losses is None:
            self.simulate_portfolio()
        return float(np.percentile(self._portfolio_losses, confidence * 100))

    def diversification_benefit(self, confidence: float = 0.999) -> float:
        """
        Diversification benefit = sum_of_standalone_VaRs − portfolio_VaR.

        Under independence, the portfolio VaR is always ≤ the sum of
        standalone VaRs (sub-additivity holds for symmetric distributions).
        """
        standalone_sum = sum(m.var(confidence) for m in self.cell_models)
        return standalone_sum - self.portfolio_var(confidence)
