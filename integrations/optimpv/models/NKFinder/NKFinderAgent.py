"""NKFinderAgent: recover n,k (and optionally thicknesses) from R/T spectra in optimPV.

Staged in the optiTMM repository, to be copied to
``optimpv/models/NKFinder/NKFinderAgent.py``. The agent wraps an
``optitmm.inversion.InversionProblem`` (ADR 0002 of optiTMM: optiTMM owns the
problem, optimPV searches it):

* the optimPV optimizers (BO, pymoo, emcee, ...) search the dispersion-model
  parameters, thicknesses, baselines and, optionally, the noise levels;
* :meth:`run_Ax` returns one loss per measured spectrum;
* :meth:`refine` then runs optiTMM's Kramers-Kronig refinement from the best
  point and returns the n,k;
* :meth:`log_likelihood_jax` and :meth:`numpyro_model` give a pure-JAX log
  density for gradient-based samplers such as numpyro's NUTS.

FitParam names
--------------
* ``model__<term index>__<parameter>``: dispersion-model parameter, e.g. ``model__1__E0``
* ``d_<sample>``: thickness of the unknown film in a sample (m)
* ``a_<measurement>``, ``b_<measurement>``: baseline (measured = a * computed + b);
  needs ``InversionProblem(..., baseline=True)``
* ``sigma_<measurement>``: noise level of a measurement (fraction, 0-1)

Parameters without a FitParam keep their value in the InversionProblem.
:meth:`default_params` builds FitParams for everything the problem leaves free.

Metric
------
The default metric ``'chi2'`` is ``-2 log L`` of the Gaussian likelihood:
``sum(((computed - measured) / sigma)^2 + log(2 pi sigma^2))``. With fixed
noise levels the second term is a constant; with free ones it keeps sigma from
growing without bound. ``-0.5 * loss`` is then the log-likelihood that
optimPV's emcee optimizer expects. Any metric of ``optimpv.general.calc_metric``
works too (``nllh``/``llh`` get ``sample_weight = 1/sigma^2``).
"""

######### Package Imports #########################################################################

import copy, warnings

import numpy as np
import jax
import jax.numpy as jnp

from optimpv import *
from optimpv.general.general import calc_metric, loss_function
from optimpv.general.BaseAgent import BaseAgent

from optitmm.inversion import InversionProblem, Sample
from optitmm.materials import DispersionModel


######### Agent Definition #######################################################################
class NKFinderAgent(BaseAgent):
    """optimPV agent for the optiTMM inversion problem.

    Each measured spectrum of the inversion problem is one objective; see the
    module docstring for the FitParam names and the metric.

    Parameters
    ----------
    problem : optitmm.inversion.InversionProblem
        Samples, measurements, starting dispersion model and wavelength grid.
    params : list of FitParam, optional
        Parameters to search; by default :meth:`default_params`.
    metric : str or list of str, optional
        One per measurement (or one for all), by default 'chi2'.
    loss : str or list of str, optional
        optimPV loss applied to the metric, by default 'linear'.
    threshold : float or list, optional
        Objective thresholds (multi-objective BO); by default 4 x the number
        of points for 'chi2' (reduced chi2 of 4) and 1 otherwise.
    minimize : bool or list, optional
        Whether each objective is minimised, by default True.
    free_noise : bool, optional
        Add ``sigma_<measurement>`` FitParams to the default parameters, by
        default False.
    noise_bounds : tuple, optional
        Bounds of the free noise levels, by default (1e-4, 0.1).
    name : str, optional
        Agent name, by default 'NK'.

    Attributes
    ----------
    problem : optitmm.inversion.InversionProblem
        The wrapped inversion problem.
    measurements : list of optitmm.inversion.Measurement
        The measured spectra, in the problem's order.
    data : list of numpy.ndarray
        Measured values, one array per measurement on the problem's wavelength grid.
    exp_format : list of str
        Measurement names, one objective each.
    dk : jax.Array or None
        KK-refinement correction to k from the last :meth:`refine`.
    result : optitmm.inversion.InversionResult or None
        Result of the last :meth:`refine`.

    Raises
    ------
    TypeError
        If ``problem`` is not an InversionProblem.
    ValueError
        If a per-measurement argument has the wrong length, or a FitParam name
        is not understood (see :meth:`key`).
    """

    def __init__(self, problem, params=None, metric='chi2', loss='linear', threshold=None,
                 minimize=True, free_noise=False, noise_bounds=(1e-4, 0.1), name='NK'):
        if not isinstance(problem, InversionProblem):
            raise TypeError('problem must be an optitmm.inversion.InversionProblem')
        self.problem = problem
        self.name = name
        self.free_noise = free_noise
        self.noise_bounds = tuple(noise_bounds)
        self.measurements = [m for _, m, _ in problem._meas]
        self.data = [np.asarray(d) for _, _, d in problem._meas]
        self.exp_format = [m.name for m in self.measurements]
        n = len(self.exp_format)

        def per_meas(value, what):
            values = list(value) if isinstance(value, (list, tuple)) else [value] * n
            if len(values) != n:
                raise ValueError(f'{what} needs one entry per measurement ({self.exp_format})')
            return values

        self.metric = per_meas(metric, 'metric')
        self.loss = per_meas(loss, 'loss')
        self.minimize = per_meas(minimize, 'minimize')
        if threshold is None:
            threshold = [4.0 * d.size if mt == 'chi2' else 1.0 for mt, d in zip(self.metric, self.data)]
        self.threshold = per_meas(threshold, 'threshold')
        self.params = self.default_params() if params is None else params
        self._keys = {p.name: self.key(p.name) for p in self.params}
        self.all_agent_metrics = self.get_all_agent_metric_names()
        self.tracking_metric = None
        self.all_agent_tracking_metrics = None
        self._predict = jax.jit(lambda p: problem.predict(p))
        self.dk = None
        self.result = None

    # -- parameters ----------------------------------------------------------------------------

    def key(self, name):
        """InversionProblem key (or ``('sigma', measurement)``) of a FitParam name.

        Parameters
        ----------
        name : str
            FitParam name, e.g. ``model__1__E0``, ``d_<sample>``,
            ``a_<measurement>``, ``b_<measurement>`` or ``sigma_<measurement>``.

        Returns
        -------
        key : tuple
            ``('model', term index, parameter)``, ``('thickness', sample)``,
            ``('baseline_a', measurement)``, ``('baseline_b', measurement)`` or
            ``('sigma', measurement)``.

        Raises
        ------
        ValueError
            If the name is malformed, unknown, names no measurement, or matches
            no parameter of the inversion problem (baselines need
            ``InversionProblem(..., baseline=True)``).
        """
        if name.startswith('model__'):
            try:
                _, ti, pname = name.split('__')
                key = ('model', int(ti), pname)
            except ValueError:
                raise ValueError(f'{name}: model parameters read model__<term index>__<parameter>')
        elif name.startswith('d_'):
            key = ('thickness', name[2:])
        elif name.startswith('a_'):
            key = ('baseline_a', name[2:])
        elif name.startswith('b_'):
            key = ('baseline_b', name[2:])
        elif name.startswith('sigma_'):
            if name[6:] not in self.exp_format:
                raise ValueError(f'{name}: no measurement {name[6:]} (have {self.exp_format})')
            return ('sigma', name[6:])
        else:
            raise ValueError(f'Unknown NKFinder parameter {name}')
        if key not in self.problem.params:
            hint = ' (baselines need InversionProblem(..., baseline=True))' if key[0].startswith('baseline') else ''
            raise ValueError(f'{name} matches no parameter of the inversion problem{hint}')
        return key

    @staticmethod
    def param_name(key):
        """FitParam name of an InversionProblem key; the inverse of :meth:`key`.

        Parameters
        ----------
        key : tuple
            ``('model', term index, parameter)``, ``('thickness', sample)``,
            ``('baseline_a', measurement)``, ``('baseline_b', measurement)`` or
            ``('sigma', measurement)``.

        Returns
        -------
        name : str
            E.g. ``model__1__E0`` or ``d_<sample>``.
        """
        kind = key[0]
        if kind == 'model':
            return f'model__{key[1]}__{key[2]}'
        prefix = {'thickness': 'd_', 'baseline_a': 'a_', 'baseline_b': 'b_', 'sigma': 'sigma_'}[kind]
        return prefix + key[1]

    def default_params(self):
        """FitParams for every free parameter of the InversionProblem (+ noise levels).

        Start values are clipped to the bounds. Thicknesses are rescaled with
        ``fscale=1e-9`` (the optimiser works in nm, the agent in m). With
        ``free_noise``, a log-scale ``sigma_<measurement>`` FitParam within
        ``noise_bounds`` is added per measurement.

        Returns
        -------
        params : list of FitParam
            The FitParams.
        """
        params = []
        for key, par in self.problem.params.items():
            if not par.free:
                continue
            name = self.param_name(key)
            value = float(np.clip(par.value, *par.bounds))
            if key[0] == 'thickness':
                # fscale 1e-9: the optimiser works in nm, the agent in m
                params.append(FitParam(name=name, value=value, bounds=list(par.bounds), rescale=True,
                                       fscale=1e-9, unit='m', display_name=f'd {key[1]}'))
            else:
                params.append(FitParam(name=name, value=value, bounds=list(par.bounds), rescale=False))
        if self.free_noise:
            for m in self.measurements:
                value = float(np.clip(m.noise, *self.noise_bounds))
                params.append(FitParam(name=f'sigma_{m.name}', value=value, bounds=list(self.noise_bounds),
                                       log_scale=True, rescale=False))
        return params

    def physical(self, parameters):
        """Problem-parameter dict and noise levels for optimiser-scaled ``parameters``.

        Parameters
        ----------
        parameters : dict
            ``{FitParam name: value}`` as the optimiser sees them.

        Returns
        -------
        p : dict
            ``{problem key: physical value}``: the problem's current values,
            overridden by ``parameters``.
        sigma : dict
            ``{measurement name: noise level}``.
        """
        values = self.params_rescale(parameters, self.params)
        p = self.problem.current()
        sigma = {m.name: m.noise for m in self.measurements}
        for name, value in values.items():
            key = self._keys.get(name) or self.key(name)
            if key[0] == 'sigma':
                sigma[key[1]] = float(value)
            else:
                p[key] = float(value)
        return p, sigma

    def set_values(self, values, scaled=False):
        """Move FitParams (and the problem's parameters) to ``values``.

        Names this agent does not know are skipped, so another agent's best point
        can be passed in. FitParam values are clipped to their bounds; fixed
        FitParams are left alone. Noise levels are set on the measurements.

        Parameters
        ----------
        values : dict
            Maps FitParam names to physical values (or optimiser-scaled ones with
            ``scaled=True``), e.g. the best point of an optimisation.
        scaled : bool, optional
            Whether ``values`` are optimiser-scaled, by default False.
        """
        if scaled:
            values = self.params_rescale(values, self.params)
        for par in self.params:
            if par.name in values and par.type != 'fixed':
                v = float(values[par.name])
                if par.bounds is not None:
                    v = float(np.clip(v, *par.bounds))
                par.value = v
                par.start_value = v
        for name, value in values.items():
            try:
                key = self._keys.get(name) or self.key(name)
            except ValueError:
                continue
            if key[0] == 'sigma':
                m = self.measurements[self.exp_format.index(key[1])]
                m.noise = float(value)
            else:
                self.problem.params[key].value = float(value)

    # -- forward model and metrics ---------------------------------------------------------------

    def run(self, parameters):
        """Computed spectra, one per measurement, on the problem's wavelength grid.

        Parameters
        ----------
        parameters : dict
            ``{FitParam name: value}`` as the optimiser sees them.

        Returns
        -------
        spectra : list of numpy.ndarray
            Computed reflectance or transmittance, one per measurement.
        """
        p, _ = self.physical(parameters)
        return [np.asarray(s) for s in self._predict(p)]

    def nk(self, parameters=None):
        """Complex n + ik of the unknown film (model only) on the problem's grid.

        Parameters
        ----------
        parameters : dict, optional
            ``{FitParam name: value}`` as the optimiser sees them; by default the
            problem's current values.

        Returns
        -------
        nk : numpy.ndarray
            Complex refractive index of the dispersion model, without KK
            refinement.
        """
        p = self.problem.current() if parameters is None else self.physical(parameters)[0]
        return np.asarray(self.problem.nk(p))

    def _metric(self, i, y, yfit, sigma):
        """Metric of measurement ``i``; NaN if ``yfit`` has NaNs (see the module doc)."""
        metric = self.metric[i]
        if np.isnan(yfit).any():
            return np.nan
        if metric == 'chi2':
            return float(np.sum(((yfit - y) / sigma) ** 2 + np.log(2 * np.pi * sigma ** 2)))
        weight = np.full(y.shape, 1 / sigma ** 2) if metric.lower() in ('nllh', 'llh') else None
        return calc_metric(y, yfit, sample_weight=weight, metric_name=metric)

    def run_Ax(self, parameters):
        """{metric name: loss}, one entry per measured spectrum.

        Parameters
        ----------
        parameters : dict
            ``{FitParam name: value}`` as the optimiser sees them.

        Returns
        -------
        losses : dict
            ``{metric name: loss}``, one entry per measured spectrum.
        """
        p, sigma = self.physical(parameters)
        predicted = self._predict(p)
        out = {}
        for i, (m, y, yfit) in enumerate(zip(self.measurements, self.data, predicted)):
            value = self._metric(i, y, np.asarray(yfit), sigma[m.name])
            out[self.all_agent_metrics[i]] = loss_function(value, loss=self.loss[i])
        return out

    # -- likelihood and prior (for samplers) -----------------------------------------------------

    def log_likelihood_jax(self, values):
        """Gaussian log-likelihood as a pure-JAX function of physical FitParam values.

        Missing names keep the problem's current values. Differentiable, jit- and
        vmap-compatible: this is the hook for gradient-based samplers.

        Parameters
        ----------
        values : dict
            ``{FitParam name: physical value}``; values may be JAX arrays or tracers.

        Returns
        -------
        log_l : jax.Array
            Log-likelihood summed over all measured spectra (a scalar).
        """
        p = self.problem.current()
        sigma = {m.name: m.noise for m in self.measurements}
        for name, value in values.items():
            key = self._keys.get(name) or self.key(name)
            if key[0] == 'sigma':
                sigma[key[1]] = value
            else:
                p[key] = value
        total = 0.0
        for m, y, yfit in zip(self.measurements, self.data, self.problem.predict(p)):
            s = sigma[m.name]
            total = total - 0.5 * jnp.sum(((yfit - y) / s) ** 2) - y.size * jnp.log(s * jnp.sqrt(2 * jnp.pi))
        return total

    def log_likelihood(self, parameters):
        """Gaussian log-likelihood for optimiser-scaled ``parameters`` (a float).

        Parameters
        ----------
        parameters : dict
            ``{FitParam name: value}`` as the optimiser sees them.

        Returns
        -------
        log_l : float
            See :meth:`log_likelihood_jax`.
        """
        values = self.params_rescale(parameters, self.params)
        values = {k: v for k, v in values.items() if k in self._keys}
        return float(self.log_likelihood_jax(values))

    def log_prior(self, parameters):
        """Uniform prior within the FitParam bounds (log-uniform for log_scale ones).

        Parameters
        ----------
        parameters : dict
            ``{FitParam name: value}`` as the optimiser sees them.

        Returns
        -------
        log_p : float
            Normalised log prior density of the free FitParams; ``-inf`` outside
            the bounds.
        """
        values = self.params_rescale(parameters, self.params)
        total = 0.0
        for par in self.params:
            if par.type == 'fixed':
                continue
            lo, hi = par.bounds
            v = values[par.name]
            if not lo <= v <= hi:
                return -np.inf
            total -= np.log(v * np.log(hi / lo)) if par.log_scale else np.log(hi - lo)
        return float(total)

    def numpyro_model(self):
        """A numpyro model: FitParam priors + this likelihood (needs numpyro installed).

        Use with ``numpyro.infer.MCMC(numpyro.infer.NUTS(agent.numpyro_model()), ...)``.
        Free FitParams get uniform priors within their bounds; log_scale ones are
        sampled uniformly in log10 as ``<name>_log10``.

        Returns
        -------
        model : callable
            numpyro model function without arguments.
        """
        import numpyro
        import numpyro.distributions as dist

        free = [p for p in self.params if p.type != 'fixed']

        def model():
            values = {}
            for par in free:
                lo, hi = par.bounds
                if par.log_scale:
                    values[par.name] = 10 ** numpyro.sample(par.name + '_log10', dist.Uniform(np.log10(lo), np.log10(hi)))
                else:
                    values[par.name] = numpyro.sample(par.name, dist.Uniform(lo, hi))
            numpyro.factor('log_likelihood', self.log_likelihood_jax(values))

        return model

    # -- stages around the optimiser -------------------------------------------------------------

    def thickness_search(self, transparent_range, **kwargs):
        """Run optiTMM's built-in thickness search (stage 0) and adopt its thicknesses.

        Fits a Cauchy n over the transparent range and moves the thickness
        FitParams (and the problem's thicknesses) to the result.

        Parameters
        ----------
        transparent_range : tuple of float
            ``(lo, hi)`` wavelengths in m where k of the unknown material is negligible.
        **kwargs
            Passed to ``InversionProblem.thickness_search`` (``n_range``, ``num_n``,
            ``num_d``).

        Returns
        -------
        stage : optitmm.inversion.FitStage
            The optiTMM stage-0 result.
        """
        stage = self.problem.thickness_search(transparent_range, **kwargs)
        self.set_values({self.param_name(k): v for k, v in stage.params.items() if k[0] == 'thickness'})
        return stage

    def cauchy_agent(self, transparent_range, A_bounds=(1.2, 2.8), B_bounds=(-0.05, 0.2), **kwargs):
        """A stage-0 agent for optimPV: Cauchy n (k = 0) over ``transparent_range``.

        The new agent has the same samples, thickness bounds (starting from the
        current thicknesses) and baselines. Optimise it, then pass its best point
        to :meth:`set_values` of this agent to start from those thicknesses.

        Parameters
        ----------
        transparent_range : tuple of float
            ``(lo, hi)`` wavelengths in m where k of the unknown material is
            negligible; the fit uses the problem's grid wavelengths inside it.
        A_bounds : tuple of float, optional
            Bounds of the Cauchy ``A``, by default (1.2, 2.8); ``A`` starts at
            their mean.
        B_bounds : tuple of float, optional
            Bounds of the Cauchy ``B``, by default (-0.05, 0.2); ``B`` starts at 0.
        **kwargs
            Passed to the new :class:`NKFinderAgent` (e.g. ``metric``, ``free_noise``).

        Returns
        -------
        agent : NKFinderAgent
            Agent named ``<name>_cauchy``.

        Raises
        ------
        ValueError
            If the transparent range holds fewer than 5 grid wavelengths.
        """
        pr = self.problem
        wl = pr.wavelengths[(pr.wavelengths >= transparent_range[0]) & (pr.wavelengths <= transparent_range[1])]
        if wl.size < 5:
            raise ValueError('The transparent range holds fewer than 5 grid wavelengths')
        samples = [Sample(s.name, s.stack, s.measurements, pr.params[('thickness', s.name)].bounds,
                          s.thickness_spread) for s in pr.samples]
        start = float(np.mean(A_bounds))
        model = DispersionModel.from_spec([{'term': 'cauchy', 'A': start, 'B': 0.0}], 'cauchy')
        bb = None
        if pr.baseline:
            m0 = self.measurements[0].name
            bb = (pr.params[('baseline_a', m0)].bounds, pr.params[('baseline_b', m0)].bounds)
        problem = InversionProblem(model, samples, wl, pr.library.materials_dir,
                                   model_bounds={(0, 'A'): tuple(A_bounds), (0, 'B'): tuple(B_bounds)},
                                   baseline=pr.baseline, **({'baseline_bounds': bb} if bb else {}))
        for s in pr.samples:
            problem.params[('thickness', s.name)].value = pr.params[('thickness', s.name)].value
        return NKFinderAgent(problem, name=self.name + '_cauchy', **kwargs)

    def refine(self, parameters=None, scaled=True, smoothness=2e-3, transparent_range=None,
               maxiter=5000, refit_parameters=False):
        """KK refinement (optiTMM stage 2) from ``parameters``, e.g. the best point.

        Parameters
        ----------
        parameters : dict, optional
            Starting point, passed to :meth:`set_values`; by default the current
            values.
        scaled : bool, optional
            Whether ``parameters`` are optimiser-scaled, by default True.
        smoothness : float, optional
            Prior standard deviation of the second difference of the k correction
            (smaller = smoother), by default 2e-3.
        transparent_range : tuple of float, optional
            ``(lo, hi)`` in m where the k correction is held at zero, by default None.
        maxiter : int, optional
            Maximum number of optimiser iterations, by default 5000.
        refit_parameters : bool, optional
            Fit the free problem parameters together with the correction, by
            default False.

        Returns
        -------
        result : optitmm.inversion.InversionResult
            Result whose ``nk`` is the refined n + ik, with stages ``'model_fit'``
            and ``'kk_refinement'``; it is also kept as ``self.result`` (and the
            correction as ``self.dk``).
        """
        if parameters is not None:
            self.set_values(parameters, scaled=scaled)
        stages = {'model_fit': self.problem._stage_stats(self.problem.current(), [])}
        stage, dk = self.problem.refine_kk(smoothness, maxiter=maxiter, refit_parameters=refit_parameters,
                                           transparent_range=transparent_range)
        stages['kk_refinement'] = stage
        self.dk = dk
        self.result = self.problem.result(stages, dk)
        return self.result

    def get_result(self, parameters=None, scaled=True):
        """InversionResult at ``parameters`` without KK refinement.

        Parameters
        ----------
        parameters : dict, optional
            Point to evaluate, passed to :meth:`set_values`; by default the
            current values.
        scaled : bool, optional
            Whether ``parameters`` are optimiser-scaled, by default True.

        Returns
        -------
        result : optitmm.inversion.InversionResult
            Result with the single stage ``'model_fit'``.
        """
        if parameters is not None:
            self.set_values(parameters, scaled=scaled)
        stages = {'model_fit': self.problem._stage_stats(self.problem.current(), [])}
        return self.problem.result(stages)
