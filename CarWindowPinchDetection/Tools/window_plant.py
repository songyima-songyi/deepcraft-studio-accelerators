"""Physics model for the window motor and glass."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numba import njit


@dataclass(frozen=True)
class PlantParameters:
    """Fixed motor and glass properties shared across simulation scenarios.

    Lengths are in meters, velocities in meters per second, forces in newtons,
    and temperatures in degrees Celsius. Seal engagement is a fraction of
    the total glass travel.
    """

    resistance: float = 1.0
    inductance: float = 0.001
    reference_temperature: float = 20.0
    copper_coefficient: float = 0.00393
    motor_force_constant: float = 40.0
    back_emf_constant: float = 0.02 / 0.0003
    mass: float = 30.0
    travel: float = 0.4
    coulomb_closing: float = 60.0
    coulomb_opening: float = 40.0
    viscous_closing: float = 200.0
    viscous_opening: float = 100.0
    velocity_regularization: float = 0.001
    end_stiffness: float = 30000.0
    end_damping: float = 150.0
    seal_force: float = 30.0
    seal_engagement: float = 0.9

    def coefficients(self):
        """Validate the plant and pack its fields in solver column order."""
        c = np.array(tuple(self.__dict__.values()), dtype=np.float64)
        if (not np.isfinite(c).all() or np.any(c[[0, 1, 6, 7, 12]] <= 0)
                or np.any(c[[4, 5, 8, 9, 10, 11, 13, 14, 15]] < 0)
                or not 0 <= c[16] < 1):
            raise ValueError("Invalid plant parameters")
        return c


@dataclass(frozen=True)
class Scenario:
    """Operating conditions that can vary between recordings or samples.

    The obstacle position is in meters. The guide distortion center and width
    are fractions of glass travel. Winding temperature in degrees Celsius
    adjusts the motor's resistance.
    """

    obstacle_enabled: bool = False
    obstacle_position: float = 0.4
    obstacle_stiffness: float = 10000.0
    obstacle_damping: float = 0.0
    environment_scale: float = 1.0
    aging_scale: float = 1.0
    distortion_amplitude: float = 0.0
    distortion_center: float = 0.5
    distortion_width: float = 0.1
    ambient_temperature: float = 20.0
    winding_temperature: float = 20.0
    seal_scale: float = 1.0

    def coefficients(self, parameters):
        """Validate and pack scenario fields, including the winding resistance check."""
        if not isinstance(self.obstacle_enabled, (bool, np.bool_)):
            raise ValueError("obstacle_enabled must be boolean")
        w = np.array(tuple(self.__dict__.values()), dtype=np.float64)
        if (not np.isfinite(w).all() or np.any(w[[2, 3, 4, 5, 6, 11]] < 0)
                or not 0 <= w[7] <= 1 or w[8] <= 0
                or 1 + parameters.copper_coefficient * (w[10] - parameters.reference_temperature) <= 0):
            raise ValueError("Invalid plant scenario")
        return w


@njit
def derivative(state, voltage, w, c):
    """Return the state derivative and the instantaneous position and force breakdown.

    State order is (current, velocity, position); positive velocity closes
    the window. The breakdown is (position, velocity, motor force, guide
    force, seal force, obstacle force, lower-stop force, upper-stop force).
    Obstacle force is reported as a magnitude and subtracted from motor force.
    """
    current, velocity, position = state
    motor = c[4] * current
    normalized = min(max(position / c[7], 0.0), 1.0)
    distortion = 1.0 + w[6] * np.exp(-0.5 * ((normalized - w[7]) / w[8]) ** 2)
    reg = velocity / np.sqrt(velocity * velocity + c[12] * c[12])
    viscous = c[10] if velocity >= 0 else c[11]
    guide = -w[4] * w[5] * distortion * (c[8] * max(reg, 0.0) + c[9] * min(reg, 0.0) + viscous * velocity)
    progress = min(max((position / c[7] - c[16]) / (1.0 - c[16]), 0.0), 1.0)
    seal = -w[11] * c[15] * progress * progress * (3.0 - 2.0 * progress)
    obstacle = w[0] * (w[2] * max(0.0, position - w[1]) + w[3] * max(velocity, 0.0) * (position >= w[1]))
    lower = c[13] * max(0.0, -position) + c[14] * max(-velocity, 0.0) * (position <= 0.0)
    upper = -(c[13] * max(0.0, position - c[7]) + c[14] * max(velocity, 0.0) * (position >= c[7]))
    resistance = c[0] * (1.0 + c[3] * (w[10] - c[2]))
    dx = np.array([(voltage - resistance * current - c[5] * velocity) / c[1],
                   (motor + guide + seal - obstacle + lower + upper) / c[6], velocity])
    truth = np.array([position, velocity, motor, guide, seal, obstacle, lower, upper])
    return dx, truth


@njit
def advance_varying(state, voltage, w0, w1, c, dt, substeps):
    """Advance one interval with RK4 while holding its starting voltage.

    Interpolate scenario coefficients between the interval endpoints, except
    for the obstacle enabled flag, which stays at its starting value.
    """
    h = dt / substeps
    change = w1 - w0
    change[0] = 0.0
    for step in range(substeps):
        left = w0 + change * (step / substeps)
        middle = w0 + change * ((step + 0.5) / substeps)
        right = w0 + change * ((step + 1.0) / substeps)
        k1, _ = derivative(state, voltage, left, c)
        k2, _ = derivative(state + h * k1 / 2, voltage, middle, c)
        k3, _ = derivative(state + h * k2 / 2, voltage, middle, c)
        k4, _ = derivative(state + h * k3, voltage, right, c)
        state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return state


@njit
def _run(voltage, initial, w, c, dt, substeps):
    """Record the state and force breakdown at each fixed-grid input sample."""
    n = len(voltage)
    states = np.empty((n, 3))
    truth = np.empty((n, 8))
    state = initial.copy()
    for k in range(n):
        states[k] = state
        _, truth[k] = derivative(state, voltage[k], w[k], c)
        if k + 1 < n:
            state = advance_varying(state, voltage[k], w[k], w[k + 1], c, dt, substeps)
    return states, truth


def scenario_array(scenario, parameters, signals, count):
    """Return one validated row of scenario coefficients per input sample.

    Overrides are keyed by scenario field name. A scalar applies to the whole
    recording; a sampled override must have exactly one value per input.
    Columns stay in scenario field order for the solver.
    """
    base = scenario.coefficients(parameters)
    fields = tuple(scenario.__dict__)
    w = np.repeat(base[None, :], count, axis=0)
    if signals is not None:
        if not isinstance(signals, dict):
            raise ValueError("scenario_signals must be a mapping")
        unknown = set(signals) - set(fields)
        if unknown:
            raise ValueError(f"Unknown scenario signals: {sorted(unknown)}")
        for name, value in signals.items():
            values = np.asarray(value, dtype=np.float64)
            if values.ndim > 1 or (values.ndim == 1 and len(values) != count):
                raise ValueError(f"Scenario signal {name} must be scalar or match voltage length")
            w[:, fields.index(name)] = values
    if (not np.isfinite(w).all() or np.any((w[:, 0] != 0) & (w[:, 0] != 1))
            or np.any(w[:, [2, 3, 4, 5, 6, 11]] < 0)
            or np.any((w[:, 7] < 0) | (w[:, 7] > 1)) or np.any(w[:, 8] <= 0)
            or np.any(1 + parameters.copper_coefficient *
                      (w[:, 10] - parameters.reference_temperature) <= 0)):
        raise ValueError("Invalid scenario signals")
    return w


def simulate_plant(voltage, dt=1 / 20000, initial=(0.0, 0.0, 0.0),
                   scenario=Scenario(), parameters=PlantParameters(),
                   substeps=1, scenario_signals=None):
    """Simulate a voltage trace with one sample every ``dt`` seconds.

    Hold each voltage until the next input sample, taking ``substeps`` RK4
    steps per interval. ``initial`` is (current in A, velocity in m/s,
    position in m) and becomes the first state sample. Scenario overrides
    may be scalars or have one value per voltage sample.

    Return ``time_s``, ``state``, ``truth``, ``current_a`` and ``voltage_v``.
    All arrays have one row per input sample, including sample zero; ``truth``
    contains the position, velocity and force components from ``derivative``.
    """
    voltage = np.asarray(voltage, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    if (voltage.ndim != 1 or not voltage.size or not np.isfinite(voltage).all()
            or initial.shape != (3,) or not np.isfinite(initial).all()
            or not isfinite(dt) or dt <= 0 or not isinstance(substeps, int) or substeps < 1):
        raise ValueError("Invalid voltage, initial state or integration step")
    states, truth = _run(voltage, initial, scenario_array(scenario, parameters, scenario_signals, len(voltage)),
                         parameters.coefficients(), dt, substeps)
    current = states[:, 0].copy()
    if not np.isfinite(states).all() or not np.isfinite(truth).all() or not np.isfinite(current).all():
        raise RuntimeError("Plant integration produced nonfinite values")
    return {"time_s": np.arange(len(voltage)) * dt, "state": states,
            "truth": truth, "current_a": current, "voltage_v": voltage.copy()}


@njit
def _run_timeseries(time, voltage, initial, w, c, max_step):
    """Integrate between input knots without exceeding the requested step size."""
    states = np.empty((len(time), 3))
    truth = np.empty((len(time), 8))
    state = initial.copy()
    for k in range(len(time)):
        states[k] = state
        _, truth[k] = derivative(state, voltage[k], w[k], c)
        if k + 1 < len(time):
            dt = time[k + 1] - time[k]
            substeps = max(1, int(np.ceil(dt / max_step)))
            state = advance_varying(state, voltage[k], w[k], w[k + 1], c, dt, substeps)
    return states, truth


def simulate_plant_timeseries(time_s, voltage, *, output_dt=0.005, max_step=1 / 20000,
                              initial=(0.0, 0.0, 0.0), scenario=Scenario(),
                              parameters=PlantParameters(),
                              scenario_signals=None):
    """Simulate voltage at strictly increasing, possibly uneven times in seconds.

    A scalar voltage applies to the whole run; otherwise one value is held
    from each input time to the next. Continuous scenario signals are
    interpolated between input times; the obstacle enabled flag is held.
    ``max_step`` bounds the RK4 step size in seconds.

    Return the same arrays as ``simulate_plant``, sampled from the first
    input time every ``output_dt`` seconds. Include the final input time
    even if it falls between output samples.
    """
    time = np.asarray(time_s, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0) or initial.shape != (3,)
            or not np.isfinite(initial).all() or not isfinite(output_dt) or output_dt <= 0
            or not isfinite(max_step) or max_step <= 0):
        raise ValueError("Invalid input time, initial state or integration step")
    if voltage.ndim == 0:
        voltage = np.full(len(time), voltage)
    if voltage.shape != time.shape or not np.isfinite(voltage).all():
        raise ValueError("Voltage must be finite and scalar or match the input time")
    input_w = scenario_array(scenario, parameters, scenario_signals, len(time))
    count = int(np.floor((time[-1] - time[0]) / output_dt))
    output_time = time[0] + np.arange(count + 1) * output_dt
    output_time = output_time[output_time <= time[-1]]
    if output_time[-1] < time[-1]:
        output_time = np.append(output_time, time[-1])
    grid = np.union1d(time, output_time)
    held_index = np.searchsorted(time, grid, side="right") - 1
    grid_voltage = voltage[held_index]
    w = np.empty((len(grid), input_w.shape[1]))
    w[:, 0] = input_w[held_index, 0]
    for col in range(1, input_w.shape[1]):
        w[:, col] = np.interp(grid, time, input_w[:, col])
    states, truth = _run_timeseries(grid, grid_voltage, initial, w,
                                    parameters.coefficients(), max_step)
    current = states[:, 0]
    selected = np.searchsorted(grid, output_time)
    states, truth, current = states[selected], truth[selected], current[selected]
    if not np.isfinite(states).all() or not np.isfinite(truth).all() or not np.isfinite(current).all():
        raise RuntimeError("Plant integration produced nonfinite values")
    return {"time_s": output_time, "state": states, "truth": truth,
            "current_a": current, "voltage_v": grid_voltage[selected]}
