"""TransferMatrixAgent (v2): the optimPV transfer-matrix agent, backed by optiTMM.

Staged in the optiTMM repository; it is meant to replace
``optimpv/models/TransferMatrix/TransferMatrixAgent.py``. The physics lives in
optiTMM (JAX, analytic absorption profiles, coherent and incoherent layers);
this file only maps optimPV parameters onto an optiTMM run and turns its
results into optimPV metrics.

Two ways to describe the device
-------------------------------
* ``stack=``: an ``optitmm.Stack``, an ``optitmm.Run`` or the path of an
  optiTMM YAML run file. Name the layers that make current with ``subcells``
  (``{'active': ['PM6Y6']}``; a YAML file can carry its own).
* the original arguments (``layers``, ``thicknesses``, ``activeLayer``,
  ``mat_dir``, ``spectrum``, ``photopic_file``, ``lambda_min/max/step``),
  which keep their old meaning so existing notebooks run unchanged:
  ``layers[0]`` is an incoherent substrate lit from air whose absorption is
  included. A thickness of 0 (what the old agent used, which treated the
  substrate as a bare interface) means a 1.1 mm glass substrate
  (``LEGACY_SUBSTRATE_THICKNESS``); ``d_0`` sets it. The last entry is the
  semi-infinite exit medium, and
  ``activeLayer`` becomes the single subcell ``'active'``. ``x_step`` is
  accepted and ignored: absorption profiles are analytic.

Parameters understood by :meth:`run` (all SI, after ``params_rescale``)
------------------------------------------------------------------------
* ``d_<i>`` / ``d_<layer name>``: thickness of a layer. ``i`` counts like the
  old agent (``layers`` list index, or the stack's layer index).
* ``nk_<i>`` / ``nk_<layer name>``: material of a layer (a name looked up as
  ``nk_<name>.txt``, as before). ``nk_exit`` / ``nk_incident`` change the
  outer media; with the old arguments ``nk_<last index>`` is the exit medium.
* ``model__<layer name>__<term index>__<parameter>``: a parameter of a layer
  whose material is a dispersion model, e.g. ``model__absorber__1__E0``.
* anything else is ignored (it may belong to another agent).

exp_format
----------
Scalars: ``Jsc`` (sum over subcells, A/m^2), ``Jsc_<subcell>``, ``mismatch``
(max - min subcell Jsc), ``parasitic`` (Jsc lost in the other layers), ``AVT``
and ``LUE``. Spectra: ``R``, ``T`` and ``A_<layer or subcell>``, compared with
``y`` at the wavelengths ``X`` (m; default: the run's wavelengths).
"""

######### Package Imports #########################################################################

import copy, dataclasses, os, warnings
from pathlib import Path

import numpy as np

from optimpv import *
from optimpv.general.general import calc_metric, loss_function, transform_data
from optimpv.general.BaseAgent import BaseAgent

import optitmm as ot
from optitmm.materials import DispersionModel

SCALAR_FORMATS = ('Jsc', 'AVT', 'LUE', 'mismatch', 'parasitic')
SPECTRUM_FORMATS = ('R', 'T')
LEGACY_SUBSTRATE_THICKNESS = 1.1e-3  # m, replaces the old agents' substrate thickness of 0


def _as_list(value, n=None):
    """Wrap ``value`` in a list (``n`` Nones for None); lists and tuples are copied."""
    if value is None:
        return [None] * (n or 1)
    if isinstance(value, (str, bytes, int, float, bool)) or not isinstance(value, (list, tuple)):
        return [value]
    return list(value)


def legacy_run(layers, thicknesses, activeLayer, lambda_min, lambda_max, lambda_step,
               mat_dir, spectrum, photopic_file):
    """Translate the original TransferMatrixAgent arguments into an optiTMM Run.

    ``layers[0]`` becomes an incoherent substrate lit from air (a thickness of 0
    means ``LEGACY_SUBSTRATE_THICKNESS``, 1.1 mm), the films in between become
    coherent layers, the last entry becomes the exit medium and ``activeLayer``
    becomes the single subcell ``'active'``.

    Parameters
    ----------
    layers : list of str
        Material names (``nk_<name>.txt`` in ``mat_dir``): substrate, films,
        exit medium.
    thicknesses : list of float
        Thicknesses in m, one per entry of ``layers`` (the last one is unused).
    activeLayer : int
        Index in ``layers`` of the layer that makes current.
    lambda_min, lambda_max, lambda_step : float
        Wavelength grid in m.
    mat_dir : str
        Directory of the nk files and spectra.
    spectrum : str
        Illumination spectrum file.
    photopic_file : str or None
        Photopic response file, needed for AVT and LUE.

    Returns
    -------
    run : optitmm.Run
        The run, with stack, wavelengths, illumination, photopic response and
        subcell ``'active'``.

    Raises
    ------
    ValueError
        If ``layers`` and ``thicknesses`` differ in length, ``layers`` has fewer
        than 3 entries, or ``activeLayer`` does not index a film between the
        substrate and the exit medium.
    """
    if len(layers) != len(thicknesses):
        raise ValueError('layers and thicknesses must have the same length')
    if len(layers) < 3:
        raise ValueError('layers needs a substrate, at least one film and the exit medium')
    if activeLayer is None or not 0 < activeLayer < len(layers) - 1:
        raise ValueError('activeLayer must index a film between the substrate and the exit medium')
    films = [ot.Layer(layers[0], thicknesses[0] or LEGACY_SUBSTRATE_THICKNESS, coherent=False)]
    films += [ot.Layer(m, t) for m, t in zip(layers[1:-1], thicknesses[1:-1])]
    stack = ot.Stack(films, incident='Air', exit=layers[-1])
    return ot.Run(stack, ot.wavelength_range(lambda_min, lambda_max, lambda_step),
                  illumination=spectrum, materials_dir=mat_dir, photopic=photopic_file,
                  subcells={'active': [stack.names[activeLayer]]})


######### Agent Definition #######################################################################
class TransferMatrixAgent(BaseAgent):
    """optimPV agent for transfer-matrix simulations with optiTMM.

    The device is given either as ``stack`` (an optiTMM Stack, Run or YAML run
    file) or, when ``stack`` is None, by the original arguments (``layers``,
    ``thicknesses``, ``activeLayer``, ...), which keep their old meaning; see the
    module docstring for both, and for the parameter names and exp_format values.

    Parameters
    ----------
    params : list of FitParam
        Parameters of the optimisation (see the module docstring for names).
    y : array-like or list, optional
        Target data, one entry per exp_format, by default None.
    layers : list of str, optional
        Original argument: material names, substrate first and exit medium last.
        Used only when ``stack`` is None (then required), by default None.
    thicknesses : list of float, optional
        Original argument: thicknesses in m, one per entry of ``layers``; 0 for
        the substrate means 1.1 mm (``LEGACY_SUBSTRATE_THICKNESS``). Used only
        when ``stack`` is None (then required), by default None.
    activeLayer : int, optional
        Original argument: index in ``layers`` of the layer that makes current;
        it becomes the subcell ``'active'``. By default None.
    lambda_min : float, optional
        Shortest wavelength in m, by default 350e-9.
    lambda_max : float, optional
        Longest wavelength in m, by default 800e-9.
    lambda_step : float, optional
        Wavelength step in m, by default 1e-9.
    x_step : float, optional
        Accepted for compatibility and ignored: absorption profiles are
        analytic. By default 1e-9.
    mat_dir : str, optional
        Original argument: directory of the nk files and spectra. Required when
        ``stack`` is None, by default None.
    spectrum : str, optional
        Original argument: illumination spectrum file. Required when ``stack``
        is None, by default None.
    photopic_file : str, optional
        Original argument: photopic response file, needed for AVT and LUE, by
        default None.
    exp_format : str or list of str, optional
        Outputs to compare or optimise, by default 'Jsc'.
    metric : str or list of str, optional
        As in the other optimPV agents, one per exp_format. ``metric=None`` (with
        ``loss=None``) returns the raw value, e.g. to maximise Jsc. By default None.
    loss : str or list of str, optional
        optimPV loss applied to the metric, one per exp_format; None returns the
        raw value. By default None.
    threshold : float or list of float, optional
        Objective thresholds, one per exp_format, by default 10.
    minimize : bool or list of bool, optional
        Whether each objective is minimised, by default False.
    tracking_metric : str or list of str, optional
        Metrics of extra outputs reported by run_Ax but not optimised, by
        default None (no tracking).
    tracking_loss : str or list of str, optional
        Losses of the tracked outputs, by default 'linear' for each.
    tracking_exp_format : str or list of str, optional
        Tracked outputs, by default the same as exp_format.
    tracking_y : array-like or list, optional
        Targets of the tracked outputs; by default the matching entries of ``y``
        (then every tracked format must be in exp_format).
    transforms : str or list of str, optional
        Data transformation before the metric, see optimpv.general.transform_data,
        by default 'linear'.
    name : str, optional
        Agent name, by default 'TM'.
    stack : optitmm.Stack, optitmm.Run or str, optional
        The device. A Run or YAML file carries its own wavelengths, spectra and
        subcells; with a Stack they come from the arguments below. By default
        None (use the original arguments).
    X : array-like or list, optional
        Wavelengths (m) of spectral targets in ``y``, one entry per exp_format;
        by default the run's wavelengths.
    tracking_X : array-like or list, optional
        Wavelengths (m) of the tracked spectral targets; by default the matching
        entries of ``X``.
    wavelengths : array-like, optional
        Wavelengths (m) for a Stack; default lambda_min..lambda_max.
    materials_dir : str, optional
        Where ``nk_<name>.txt`` and spectra are found (default: mat_dir or '.').
    illumination : str, optional
        Illumination spectrum file for a Stack (default: spectrum, else 'AM15G').
    photopic : str, optional
        Photopic response file for a Stack (default: photopic_file).
    subcells : dict, optional
        ``{name: [layer names]}`` for a Stack.
    angle_deg : float, optional
        Angle of incidence in degrees, passed to optiTMM for a Stack, by default 0.0.
    polarization : str, optional
        Passed to optiTMM for a Stack, by default 'unpolarized'.
    illumination_side : str, optional
        Passed to optiTMM for a Stack, by default 'front'.

    Attributes
    ----------
    run_template : optitmm.Run
        The run that parameters are applied to, with layer names frozen and the
        illumination and photopic spectra already read.
    legacy : bool
        True when the device was given by the original arguments.

    Raises
    ------
    ValueError
        If required original arguments are missing, the per-exp_format
        arguments differ in length, an exp_format is invalid or lacks what it
        needs (illumination, photopic file, subcells), or the tracking arguments
        are inconsistent.
    TypeError
        If ``stack`` is not an optitmm Stack, Run or path.
    """

    def __init__(self, params, y=None, layers=None, thicknesses=None, activeLayer=None,
                 lambda_min=350e-9, lambda_max=800e-9, lambda_step=1e-9, x_step=1e-9,
                 mat_dir=None, spectrum=None, photopic_file=None, exp_format='Jsc',
                 metric=None, loss=None, threshold=10, minimize=False,
                 tracking_metric=None, tracking_loss=None, tracking_exp_format=None,
                 tracking_y=None, transforms='linear', name='TM',
                 stack=None, X=None, tracking_X=None, wavelengths=None, materials_dir=None,
                 illumination=None, photopic=None, subcells=None, angle_deg=0.0,
                 polarization='unpolarized', illumination_side='front'):

        self.params = params
        self.y = y
        self.X = X
        self.layers = layers
        self.thicknesses = thicknesses
        self.activeLayer = activeLayer
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.lambda_step = lambda_step
        self.x_step = x_step
        self.mat_dir = mat_dir
        self.spectrum = spectrum
        self.photopic_file = photopic_file
        self.name = name
        self.transforms = transforms

        # -- the optiTMM run ---------------------------------------------------
        self.legacy = stack is None
        if self.legacy:
            if layers is None or thicknesses is None:
                raise ValueError('Give either stack= or layers= and thicknesses=')
            if mat_dir is None:
                raise ValueError('mat_dir must be defined')
            if spectrum is None:
                raise ValueError('spectrum must be defined')
            run = legacy_run(layers, thicknesses, activeLayer, lambda_min, lambda_max, lambda_step,
                             mat_dir, spectrum, photopic_file)
        elif isinstance(stack, ot.Run):
            run = stack
        elif isinstance(stack, (str, os.PathLike)):
            run = ot.load_run(stack)
        elif isinstance(stack, ot.Stack):
            wl = wavelengths if wavelengths is not None else ot.wavelength_range(lambda_min, lambda_max, lambda_step)
            run = ot.Run(stack, wl,
                         illumination=illumination or spectrum or 'AM15G',
                         materials_dir=materials_dir or mat_dir or '.',
                         photopic=photopic or photopic_file, subcells=subcells,
                         angle_deg=angle_deg, polarization=polarization,
                         illumination_side=illumination_side)
        else:
            raise TypeError('stack must be an optitmm Stack, Run or the path of a YAML run file')
        # Freeze layer names (they would follow the material when nk_<i> changes it) and read
        # the spectra once.
        frozen = [dataclasses.replace(layer, name=nm) for layer, nm in zip(run.stack.layers, run.stack.names)]
        run = dataclasses.replace(run, stack=dataclasses.replace(run.stack, layers=frozen),
                                  illumination=run.illumination_spectrum(),
                                  photopic=run.photopic_spectrum())
        self.run_template = run
        self._library = run._library

        # -- metrics -----------------------------------------------------------
        self.exp_format = _as_list(exp_format)
        n = len(self.exp_format)
        self.metric = _as_list(metric, n)
        self.loss = _as_list(loss, n)
        self.threshold = _as_list(threshold) * (n if np.ndim(threshold) == 0 else 1)
        self.minimize = _as_list(minimize) * (n if isinstance(minimize, bool) else 1)
        if not len(self.metric) == len(self.loss) == len(self.threshold) == len(self.minimize) == n:
            raise ValueError('metric, loss, threshold, minimize and exp_format must have the same length')
        for form in self.exp_format:
            self._check_format(form)
        self.X = X if isinstance(X, list) and len(X) == n else [X] * n
        self.all_agent_metrics = self.get_all_agent_metric_names()

        self.tracking_metric = tracking_metric
        self.tracking_loss = tracking_loss
        self.tracking_exp_format = tracking_exp_format
        self.tracking_y = tracking_y
        self.tracking_X = tracking_X
        if self.tracking_metric is not None:
            self.tracking_metric = _as_list(self.tracking_metric)
            m = len(self.tracking_metric)
            if self.tracking_loss is None:
                self.tracking_loss = ['linear'] * m
            elif isinstance(self.tracking_loss, str):
                self.tracking_loss = [self.tracking_loss] * m
            if self.tracking_exp_format is None:
                self.tracking_exp_format = list(self.exp_format)
            self.tracking_exp_format = _as_list(self.tracking_exp_format)
            for form in self.tracking_exp_format:
                self._check_format(form)
            if self.tracking_y is None:
                if not all(f in self.exp_format for f in self.tracking_exp_format):
                    raise ValueError('tracking_y must be provided when tracking_exp_format contains '
                                     'formats not in exp_format')
                idx = [self.exp_format.index(f) for f in self.tracking_exp_format]
                self.tracking_y = [self._y(i) for i in idx]
                if self.tracking_X is None:
                    self.tracking_X = [self.X[i] for i in idx]
            elif not isinstance(self.tracking_y, list):
                self.tracking_y = [self.tracking_y]
            if not isinstance(self.tracking_X, list):
                self.tracking_X = [self.tracking_X] * len(self.tracking_exp_format)
            if not (len(self.tracking_exp_format) == len(self.tracking_metric) == len(self.tracking_loss)
                    == len(self.tracking_y)):
                raise ValueError('tracking_exp_format, tracking_metric, tracking_loss and tracking_y '
                                 'must have the same length')
        self.all_agent_tracking_metrics = self.get_all_agent_tracking_metric_names()

    # -- set-up helpers ------------------------------------------------------------------------

    @property
    def stack(self):
        """The template's :class:`optitmm.Stack` (before parameters are applied)."""
        return self.run_template.stack

    def _check_format(self, form):
        """Check that exp_format ``form`` is valid and the run has what it needs.

        Raises
        ------
        ValueError
            If ``form`` is unknown, or needs an illumination spectrum, a photopic
            file or (enough) subcells that the run does not have.
        """
        run = self.run_template
        needs_light = form in SCALAR_FORMATS or form.startswith('Jsc_')
        if needs_light and run.illumination is None:
            raise ValueError(f'exp_format {form} needs an illumination spectrum')
        if form in ('AVT', 'LUE') and run.photopic is None:
            raise ValueError(f'exp_format {form} needs a photopic file (photopic_file=)')
        if form in ('Jsc', 'LUE', 'parasitic') and not run.subcells:
            raise ValueError(f'exp_format {form} needs at least one subcell (or activeLayer)')
        if form == 'mismatch' and len(run.subcells) < 2:
            raise ValueError('exp_format mismatch needs at least two subcells')
        if form in SCALAR_FORMATS or form in SPECTRUM_FORMATS:
            return
        if form.startswith('Jsc_') and form[4:] in run.subcells:
            return
        if form.startswith('A_') and (form[2:] in run.subcells or form[2:] in run.stack.names):
            return
        raise ValueError(f'{form} is an invalid exp_format. Possible values are: {", ".join(SCALAR_FORMATS)}, '
                         f'R, T, Jsc_<subcell> ({list(run.subcells)}), A_<layer or subcell> '
                         f'({list(run.stack.names)})')

    def _y(self, i):
        """Target data of exp_format ``i`` (``y`` itself if it is not a list)."""
        return self.y[i] if isinstance(self.y, list) else self.y

    def _layer_index(self, token):
        """Stack index of a layer token from a parameter name.

        Parameters
        ----------
        token : str
            A layer index (counted like the old agent), a layer name, or
            ``'exit'``/``'incident'``.

        Returns
        -------
        index : int or str
            The stack layer index, or ``'exit'``/``'incident'`` for the media
            (with the original arguments, index ``len(stack.layers)`` is the exit
            medium).

        Raises
        ------
        ValueError
            If a numeric index is beyond the stack.
        """
        stack = self.run_template.stack
        if token in ('exit', 'incident'):
            return token
        if token.isdigit():
            i = int(token)
            if self.legacy and i == len(stack.layers):
                return 'exit'
            if i >= len(stack.layers):
                raise ValueError(f'Layer index {i} is beyond the stack ({len(stack.layers)} layers)')
            return i
        return stack.index(token)

    # -- simulation ----------------------------------------------------------------------------

    def build_run(self, parameters):
        """optiTMM Run with ``parameters`` (rescaled, SI) applied to the template.

        ``d_*`` set thicknesses, ``nk_*`` set materials (of layers or outer media),
        ``model__*`` set dispersion-model parameters; other names are ignored.

        Parameters
        ----------
        parameters : dict
            ``{parameter name: value}`` in SI units.

        Returns
        -------
        run : optitmm.Run
            A copy of :attr:`run_template` with the new stack; it shares the
            template's cache of loaded nk files.

        Raises
        ------
        ValueError
            If a ``model__`` name is malformed, targets an outer medium or a layer
            without a dispersion model.
        KeyError
            If a model term has no parameter of that name.
        """
        base = self.run_template
        layers = list(base.stack.layers)
        media = {'incident': base.stack.incident, 'exit': base.stack.exit}
        model_updates = {}
        for key, value in parameters.items():
            if key.startswith('model__'):
                try:
                    _, layer, ti, pname = key.split('__')
                except ValueError:
                    raise ValueError(f'Model parameter {key} must read model__<layer>__<term index>__<parameter>')
                model_updates.setdefault(self._layer_index(layer), []).append((int(ti), pname, float(value)))
            elif key.startswith('d_'):
                i = self._layer_index(key[2:])
                if isinstance(i, int):
                    d = float(value)
                    if self.legacy and i == 0 and d == 0:
                        d = LEGACY_SUBSTRATE_THICKNESS
                    layers[i] = dataclasses.replace(layers[i], thickness=d)
            elif key.startswith('nk_'):
                i = self._layer_index(key[3:])
                if isinstance(i, int):
                    layers[i] = dataclasses.replace(layers[i], material=value)
                else:
                    media[i] = value
        for i, updates in model_updates.items():
            if not isinstance(i, int):
                raise ValueError('Dispersion-model parameters apply to layers, not to the outer media')
            mat = self._library.resolve(layers[i].material)
            if not isinstance(mat, DispersionModel):
                raise ValueError(f'Layer {layers[i].name} has no dispersion model to take model__ parameters')
            mp = mat.params()
            for ti, pname, value in updates:
                if pname not in mp[ti]:
                    raise KeyError(f'Term {ti} ({mat.terms[ti].kind}) of {layers[i].name} has no parameter {pname}')
                mp[ti][pname] = value
            spec = [{'term': t.kind, **p} for t, p in zip(mat.terms, mp)]
            layers[i] = dataclasses.replace(layers[i], material=DispersionModel.from_spec(spec, mat.name))
        stack = ot.Stack(layers, incident=media['incident'], exit=media['exit'])
        run = dataclasses.replace(base, stack=stack)
        run._library = self._library  # share the cache of loaded nk files
        return run

    def solve(self, parameters):
        """Full optiTMM result for optimiser-scaled ``parameters``.

        Parameters
        ----------
        parameters : dict
            ``{parameter name: value}`` as the optimiser sees them (before
            ``params_rescale``).

        Returns
        -------
        result : optitmm.RunResult
            Spectra, absorptances, profiles, generation rate and currents.
        """
        return self.build_run(self.params_rescale(parameters, self.params)).solve()

    def output(self, result, form, X=None):
        """Value of one exp_format from a RunResult (spectra interpolated onto X).

        Parameters
        ----------
        result : optitmm.RunResult
            Result of :meth:`solve`.
        form : str
            The exp_format, e.g. ``'Jsc'``, ``'Jsc_<subcell>'``, ``'AVT'``, ``'R'``
            or ``'A_<layer or subcell>'``.
        X : array-like, optional
            Wavelengths in m to interpolate spectra onto; by default the run's
            wavelengths.

        Returns
        -------
        value : float or numpy.ndarray
            A scalar (Jsc in A/m^2; NaN for AVT, LUE, mismatch or parasitic when
            optiTMM gives None) or a spectrum.
        """
        if form == 'Jsc':
            return sum(result.jsc_subcells.values())
        if form.startswith('Jsc_'):
            return result.jsc_subcells[form[4:]]
        if form in ('AVT', 'LUE', 'mismatch', 'parasitic'):
            value = {'AVT': lambda: result.avt, 'LUE': lambda: result.lue,
                     'mismatch': lambda: result.current_mismatch, 'parasitic': lambda: result.jsc_parasitic}[form]()
            return np.nan if value is None else value
        if form == 'R':
            spec = result.R
        elif form == 'T':
            spec = result.T
        else:  # A_<name>
            key = form[2:]
            sub = result.subcell_absorptance()
            spec = sub[key] if key in sub else result.absorptance[key]
        if X is None:
            return np.asarray(spec)
        return np.interp(np.asarray(X, dtype=float), result.wavelengths, np.asarray(spec))

    def target_metric(self, y, yfit=None, metric_name=None):
        """Raw value when no metric is given, else optimpv's calc_metric.

        Parameters
        ----------
        y : float or array-like
            Target data (or the raw value when no metric is given).
        yfit : float or array-like, optional
            Computed values, by default None.
        metric_name : str, optional
            Metric name for calc_metric; None or ``''`` returns ``y``.

        Returns
        -------
        value : float or array-like
            ``y``, or the metric of ``y`` against ``yfit``.
        """
        if metric_name is None or metric_name == '':
            return y
        return calc_metric(y, yfit, metric_name=metric_name)

    def run(self, parameters):
        """Run the simulation and return (Jsc, AVT, LUE) like the original agent.

        Use :meth:`solve` for everything else (spectra, per-layer currents, profiles).

        Parameters
        ----------
        parameters : dict
            ``{parameter name: value}`` as the optimiser sees them.

        Returns
        -------
        Jsc : float
            Sum over subcells in A/m^2 (NaN without subcells).
        AVT : float
            Average visible transmittance (NaN without a photopic file).
        LUE : float
            Light utilisation efficiency (NaN without a photopic file).
        """
        result = self.solve(parameters)
        jsc = sum(result.jsc_subcells.values()) if result.run.subcells else np.nan
        avt = result.avt
        lue = result.lue
        return jsc, np.nan if avt is None else avt, np.nan if lue is None else lue

    def _score(self, value, y, X, metric, loss):
        """Loss of ``value`` against ``y``; the raw metric when ``loss`` is None."""
        if loss is None:
            return self.target_metric(value, metric_name=metric)
        if self.transforms == 'linear':
            metric_value = self.target_metric(y, value, metric_name=metric)
        else:
            y_t, value_t = transform_data(y, value, X=X, X_pred=X, transforms=self.transforms)
            metric_value = self.target_metric(y_t, value_t, metric_name=metric)
        return loss_function(metric_value, loss=loss)

    def run_Ax(self, parameters):
        """Run the simulation and return {metric name: value} for the optimiser.

        Parameters
        ----------
        parameters : dict
            ``{parameter name: value}`` as the optimiser sees them.

        Returns
        -------
        values : dict
            ``{metric name: loss}`` for every exp_format, plus the tracking metrics.
        """
        result = self.solve(parameters)
        out = {}
        for i, form in enumerate(self.exp_format):
            value = self.output(result, form, self.X[i])
            out[self.all_agent_metrics[i]] = self._score(value, self._y(i), self.X[i], self.metric[i], self.loss[i])
        if self.tracking_metric is not None:
            for j, form in enumerate(self.tracking_exp_format):
                value = self.output(result, form, self.tracking_X[j])
                out[self.all_agent_tracking_metrics[j]] = self._score(
                    value, self.tracking_y[j], self.tracking_X[j], self.tracking_metric[j], self.tracking_loss[j])
        return out
