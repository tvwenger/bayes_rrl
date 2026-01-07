"""
rrl_model.py
RRLModel definition

Copyright(C) 2026 by
Trey V. Wenger; tvwenger@gmail.com
This code is licensed under MIT license (see LICENSE for details)
"""

from typing import Iterable, Optional

import numpy as np

import pymc as pm
import pytensor.tensor as pt

from bayes_spec import BaseModel
from bayes_spec.utils import gaussian


class RRLModel(BaseModel):
    """Definition of the RRLModel model."""

    def __init__(self, *args, **kwargs):
        """Initialize a new RRLModel instance"""
        # Initialize BaseModel
        super().__init__(*args, **kwargs)

        # Select features used for posterior clustering
        self._cluster_features += [
            "h_velocity",
            "h_fwhm",
            "h_amplitude",
        ]

        # Define TeX representation of each parameter
        self.var_name_map.update(
            {
                "h_velocity": r"$V_{\rm LSR, H}$ (km s$^{-1}$)",
                "h_fwhm": r"$\Delta V_{\rm H}$ (km s$^{-1}$)",
                "h_area": r"$\int T_{L, \rm H}$ dV (K km s$^{-1}$)",
                "h_amplitude": r"$T_{L, \rm H}$ (K)",
                "he_velocity_offset": r"$V_{\rm LSR, He} - V_{\rm LSR, H} + 122.1$ (km s$^{-1}$)",
                "he_velocity": r"$V_{\rm LSR, He}$ (km s$^{-1}$)",
                "log10_he_h_fwhm_ratio": r"$\log_{10}(\Delta V_{\rm He}/\Delta V_{\rm H})$",
                "he_fwhm": r"$\Delta V_{\rm He}$ (km s$^{-1}$)",
                "he_area": r"$\int T_{L, \rm He}$ dV (K km s$^{-1}$)",
                "he_amplitude": r"$T_{L, \rm He}$ (K)",
                "c_velocity_offset": r"$V_{\rm LSR, C} - V_{\rm LSR, H} + 149.5$ (km s$^{-1}$)",
                "c_velocity": r"$V_{\rm LSR, C}$ (km s$^{-1}$)",
                "log10_c_h_fwhm_ratio": r"$\log_{10}(\Delta V_{\rm C}/\Delta V_{\rm H})$",
                "c_fwhm": r"$\Delta V_{\rm C}$ (km s$^{-1}$)",
                "c_area": r"$\int T_{L, \rm C}$ dV (K km s$^{-1}$)",
                "c_amplitude": r"$T_{L, \rm C}$ (K)",
            }
        )

    def add_priors(
        self,
        prior_h_velocity: Iterable[float] = [-10.0, 10.0],
        prior_h_fwhm: Iterable[float] = [30.0, 5.0],
        prior_h_area: float = 1.0,
        prior_he_velocity_offset: float = 2.0,
        prior_he_h_fwhm_ratio: Iterable[float] = [1.0, 0.1],
        prior_he_area: float = 1.0,
        prior_c_velocity_offset: float = 2.0,
        prior_c_fwhm: Iterable[float] = [5.0, 1.0],
        prior_c_area: float = 1.0,
        prior_baseline_coeffs: Optional[dict[str, Iterable[float]]] = None,
    ):
        """Add priors and deterministics to the model

        Parameters
        ----------
        prior_h_velocity : Iterable[float], optional
            Prior distribution on H RRL centroid velocity (km s-1), by default [-10.0, 10.0], where
            h_velocity_norm ~ Beta(alpha=2.0, beta=2.0)
            h_velocity ~ prior[0] + (prior[1] - prior[0]) * h_velocity_norm
        prior_h_fwhm : Iterable[float], optional
            Prior distribution on H RRL FWHM (km s-1), by default [30.0, 5.0], where
            h_fwhm ~ Gamma(mu=prior[0], sigma=prior[1])
        prior_h_area : float, optional
            Prior distribution on H RRL area (K km s-1), by default 1.0, where
            h_area ~ HalfNormal(sigma=prior)
        prior_he_velocity_offset : float, optional
            Prior distribution on He RRL velocity offset (km s-1), by default 2.0, where
            he_velocity_offset ~ Normal(mu=0, sigma=prior)
            he_velocity = h_velocity - 122.1 km/s + he_velocity_offset
        prior_he_h_fwhm_ratio : Iterable[float], optional
            Prior distribution on He RRL FWHM/H RRL FWHM, by default [1.0, 0.1], where
            he_h_fwhm_ratio ~ Gamma(mu=prior[0], sigma=prior[1])
        prior_he_area : float, optional
            Prior distribution on He RRL area (K km s-1), by default 1.0, where
            he_area ~ HalfNormal(sigma=prior)
        prior_c_velocity_offset : float, optional
            Prior distribution on C RRL velocity offset (km s-1), by default 2.0, where
            c_velocity_offset ~ Normal(mu=0, sigma=prior)
            c_velocity = h_velocity - 149.5 km/s + c_velocity_offset
        prior_c_fwhm : Iterable[float], optional
            Prior distribution on C RRL FWHM (km s-1), by default [5.0, 1.0], where
            c_fwhm ~ Gamma(mu=prior[0], sigma=prior[1])
        prior_c_area : float, optional
            Prior distribution on C RRL area (K km s-1), by default 1.0, where
            c_area ~ HalfNormal(sigma=prior)
        prior_baseline_coeffs : Optional[dict[str, Iterable[float]]], optional
            Prior distributions on baseline polynomial coefficients for each SpecData key,
            by default None, where each coefficient has a normal prior with mean=0 and
            standard deviation given by the corresponding value in the dict.
        """
        # add polynomial baseline priors
        super().add_baseline_priors(prior_baseline_coeffs=prior_baseline_coeffs)

        with self.model:
            # H RRL Velocity (km/s; shape: clouds)
            h_velocity_norm = pm.Beta(
                "h_velocity_norm", alpha=2.0, beta=2.0, dims="cloud"
            )
            h_velocity = pm.Deterministic(
                "h_velocity",
                prior_h_velocity[0]
                + (prior_h_velocity[1] - prior_h_velocity[0]) * h_velocity_norm,
                dims="cloud",
            )

            # H RRL FWHM (km s-1; shape: clouds)
            h_fwhm = pm.Gamma(
                "h_fwhm", mu=prior_h_fwhm[0], sigma=prior_h_fwhm[1], dims="cloud"
            )

            # H RRL Area (K km s-1; shape: clouds)
            h_area_norm = pm.HalfNormal("h_area_norm", sigma=1.0, dims="cloud")
            h_area = pm.Deterministic(
                "h_area", prior_h_area * h_area_norm, dims="cloud"
            )

            # H RRL Amplitude (K; shape: clouds)
            _ = pm.Deterministic(
                "h_amplitude",
                h_area
                / (h_fwhm * np.sqrt(2 * np.pi) / (2.0 * np.sqrt(2.0 * np.log(2.0)))),
                dims="cloud",
            )

            # He RRL Velocity Offset (km/s; shape: clouds)
            he_velocity_offset_norm = pm.Normal(
                "he_velocity_offset_norm", mu=0.0, sigma=1.0, dims="cloud"
            )
            he_velocity_offset = pm.Deterministic(
                "he_velocity_offset",
                prior_he_velocity_offset * he_velocity_offset_norm,
                dims="cloud",
            )

            # He RRL Velocity (km/s; shape: clouds)
            _ = pm.Deterministic(
                "he_velocity",
                h_velocity - 122.1 + he_velocity_offset,
                dims="cloud",
            )

            # He RRL FWHM / H RRL FWHM (shape: clouds)
            he_h_fwhm_ratio = pm.Gamma(
                "he_h_fwhm_ratio",
                mu=prior_he_h_fwhm_ratio[0],
                sigma=prior_he_h_fwhm_ratio[1],
                dims="cloud",
            )

            # He RRL FWHM (km/s; shape: clouds)
            he_fwhm = pm.Deterministic(
                "he_fwhm", h_fwhm * he_h_fwhm_ratio, dims="cloud"
            )

            # He RRL Area (K km s-1; shape: clouds)
            he_area_norm = pm.HalfNormal("he_area_norm", sigma=1.0, dims="cloud")
            he_area = pm.Deterministic(
                "he_area", prior_he_area * he_area_norm, dims="cloud"
            )

            # He RRL Amplitude (K; shape: clouds)
            _ = pm.Deterministic(
                "he_amplitude",
                he_area
                / (he_fwhm * np.sqrt(2 * np.pi) / (2.0 * np.sqrt(2.0 * np.log(2.0)))),
                dims="cloud",
            )

            # C RRL Velocity Offset (km/s; shape: clouds)
            c_velocity_offset_norm = pm.Normal(
                "c_velocity_offset_norm", mu=0.0, sigma=1.0, dims="cloud"
            )
            c_velocity_offset = pm.Deterministic(
                "c_velocity_offset",
                prior_c_velocity_offset * c_velocity_offset_norm,
                dims="cloud",
            )

            # C RRL Velocity (km/s; shape: clouds)
            _ = pm.Deterministic(
                "c_velocity", h_velocity - 149.5 + c_velocity_offset, dims="cloud"
            )

            # C RRL FWHM (km s-1;shape: clouds)
            c_fwhm = pm.Gamma(
                "c_fwhm",
                mu=prior_c_fwhm[0],
                sigma=prior_c_fwhm[1],
                dims="cloud",
            )

            # C RRL Area (K km s-1; shape: clouds)
            c_area_norm = pm.HalfNormal("c_area_norm", sigma=1.0, dims="cloud")
            c_area = pm.Deterministic(
                "c_area", prior_c_area * c_area_norm, dims="cloud"
            )

            # C RRL Amplitude (K; shape: clouds)
            _ = pm.Deterministic(
                "c_amplitude",
                c_area
                / (c_fwhm * np.sqrt(2 * np.pi) / (2.0 * np.sqrt(2.0 * np.log(2.0)))),
                dims="cloud",
            )

    def add_likelihood(self):
        """Add likelihood to the model. SpecData key must be "observation"."""
        # Evaluate H line profile (shape: spectral, clouds)
        h_line_profile = gaussian(
            self.data["observation"].spectral[:, None],
            self.model["h_amplitude"],
            self.model["h_velocity"],
            self.model["h_fwhm"],
        )

        # Evaluate He line profile (shape: spectral, clouds)
        he_line_profile = gaussian(
            self.data["observation"].spectral[:, None],
            self.model["he_amplitude"],
            self.model["he_velocity"],
            self.model["he_fwhm"],
        )

        # Evaluate C line profile (shape: spectral, clouds)
        c_line_profile = gaussian(
            self.data["observation"].spectral[:, None],
            self.model["c_amplitude"],
            self.model["c_velocity"],
            self.model["c_fwhm"],
        )

        # Total line profile (shape: spectral)
        line_profile = (h_line_profile + he_line_profile + c_line_profile).sum(axis=1)

        # Add baseline model
        baseline_models = self.predict_baseline()
        predicted_observation = line_profile + baseline_models["observation"]

        with self.model:
            # Evaluate likelihood
            _ = pm.Normal(
                "observation",
                mu=predicted_observation,
                sigma=self.data["observation"].noise,
                observed=self.data["observation"].brightness,
            )
