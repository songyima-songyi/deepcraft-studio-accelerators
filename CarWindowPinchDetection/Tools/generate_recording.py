"""Generate one continuous, randomized synthetic window recording with event annotations."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np

from format_data import DATA_FILENAME, FORCE_FILENAME, write_tracks
from window_plant import PlantParameters, Scenario, simulate_plant


SAMPLE_RATE = 10000
# Keep the original 1/20000 s integration step; tracks are written at SAMPLE_RATE.
_SUBSTEPS = 20000 // SAMPLE_RATE
TARGET_BANDS_N = ((10, 30), (30, 50), (50, 70), (70, 100), (100, 150), (150, 200))
CONTACT_THRESHOLD_N = 5.0
DEFAULT_SEED = 20261208
_INITIAL_STATE = (0.0, 0.0, 0.0)
_BASE_OBSTACLE_POSITIONS = (0.11, 0.15, 0.18, 0.20, 0.25, 0.30)
_BASE_REVERSAL_TIMES = (0.96334, 1.28114, 1.52438, 1.69799, 2.11580, 2.55382)
_BASE_PEAK_FORCES = (20, 40, 60, 85, 125, 175)
_FORCE_RISE_RATES = (1279, 1215, 1145, 1057, 915, 737)
_POSITION_JITTER = (0.0003, 0.0003, 0.0004, 0.0006, 0.0010, 0.0015)
_TIMING_JITTER = (0.001, 0.001, 0.001, 0.002, 0.003, 0.004)
_TARGET_MARGINS = (7, 7, 7, 10, 15, 18)
_PINCH_HOLD_S = 2.5


def _event(event_id, event_type, start, end, direction, edges, obstacle=None, band=None,
           planned_peak=None):
    """Create planned event metadata before measuring the simulated response."""
    return {
        "event_id": event_id,
        "event_type": event_type,
        "start_time_s": start,
        "end_time_s": end,
        "commanded_direction": direction,
        "command_edges_s_and_closing_voltage_V": [list(edge) for edge in edges],
        "obstacle_position_m": obstacle,
        "obstacle_stiffness_NPerM": None if obstacle is None else Scenario().obstacle_stiffness,
        "target_peak_force_band_N": None if band is None else list(band),
        "planned_peak_force_target_N": planned_peak,
        "contact_onset_threshold_N": CONTACT_THRESHOLD_N,
    }


def _schedule(duration, rng):
    """Build an open-loop schedule for a duration in seconds using the given RNG.

    Schedule one group per complete minute, with a pinch in each target force
    band. Fill spare time with no-contact maneuvers and a final idle interval.
    Return (command edges, obstacle intervals, planned events, group count).
    Edges are (time in seconds, closing voltage in volts); obstacle intervals
    are (start in seconds, end in seconds, obstacle position in meters).
    """
    edges, pinches, events = [], [], []
    counters = {"stroke": 0, "pinch": 0, "switchback": 0}
    cursor = 0.0

    def stroke():
        """Append a full close/open cycle as two events and return its end time."""
        nonlocal cursor
        counters["stroke"] += 1
        start = cursor + rng.uniform(0.05, 0.15)
        reverse = start + rng.uniform(4.10, 4.30)
        end = reverse + rng.uniform(4.10, 4.30)
        edges.extend([(start, 11.0), (reverse, -11.0), (end, 0.0)])
        number = f"{counters['stroke']:03d}"
        events.append(_event(f"full_travel_closing_{number}", "full_travel_no_contact", start,
                             reverse, "closing", [(start, 11.0), (reverse, -11.0)]))
        events.append(_event(f"full_travel_opening_{number}", "full_travel_no_contact", reverse,
                             end, "opening", [(reverse, -11.0), (end, 0.0)]))
        return end

    def switchback(voltage_low, open_low, open_span):
        """Append a partial close followed by a reversal and return its end time."""
        nonlocal cursor
        counters["switchback"] += 1
        start = cursor
        command = start + rng.uniform(0.05, 0.15)
        close_voltage = rng.uniform(voltage_low, 11.0)
        open_voltage = rng.uniform(voltage_low, 11.0)
        reverse = command + rng.uniform(0.45, 1.40)
        end = reverse + open_low + open_span * rng.random()
        command_edges = [(command, close_voltage), (reverse, -open_voltage), (end, 0.0)]
        edges.extend(command_edges)
        events.append(_event(f"switchback_no_contact_{counters['switchback']:03d}",
                             "switchback_no_contact", start, end, "closing_then_opening",
                             command_edges))
        return end

    groups = max(1, int(duration // 60))
    for _ in range(groups):
        cursor = stroke() + rng.uniform(0.25, 0.75)
        for band_index in rng.permutation(len(TARGET_BANDS_N)):
            counters["pinch"] += 1
            band = TARGET_BANDS_N[band_index]
            margin = _TARGET_MARGINS[band_index]
            planned = rng.uniform(band[0] + margin, band[1] - margin)
            position_offset = rng.uniform(-1, 1) * _POSITION_JITTER[band_index]
            obstacle = _BASE_OBSTACLE_POSITIONS[band_index] + position_offset
            delay = rng.uniform(0.07, 0.13)
            reverse_offset = (_BASE_REVERSAL_TIMES[band_index]
                              + (planned - _BASE_PEAK_FORCES[band_index]) / _FORCE_RISE_RATES[band_index]
                              + position_offset / 0.13 + delay - 0.1
                              + rng.uniform(-1, 1) * _TIMING_JITTER[band_index])
            start = cursor
            reverse = start + reverse_offset
            end = reverse + _PINCH_HOLD_S
            command_edges = [(start + delay, 11.0), (reverse, -11.0), (end, 0.0)]
            edges.extend(command_edges)
            pinches.append((start, end, obstacle))
            events.append(_event(f"pinch_event_{counters['pinch']:03d}", "pinch_contact_open_loop",
                                 start, end, "closing", command_edges, obstacle, band, planned))
            cursor = end + rng.uniform(0.25, 0.65)
        for _ in range(rng.integers(1, 3)):
            cursor = switchback(9.0, 2.30, 0.80) + rng.uniform(0.20, 0.60)
        cursor += rng.uniform(0.20, 0.60)

    while duration - cursor > 9.5:
        if duration - cursor > 10 and rng.random() < 0.35:
            cursor = stroke() + rng.uniform(0.20, 0.60)
        else:
            cursor = switchback(8.5, 2.20, 0.90) + rng.uniform(0.20, 0.60)
    if cursor > duration:
        raise ValueError("Randomized event schedule exceeds the requested duration")
    if cursor < duration:
        events.append(_event("idle_no_contact_001", "no_contact_idle", cursor, duration, "coast", []))
    return edges, pinches, events, groups


def _sample(time_s):
    """Round a time in seconds to a zero-based index on the recording grid."""
    return int(round(time_s * SAMPLE_RATE))


def _simulate(count, edges, pinches, parameters):
    """Return arrays of commanded voltage, current, obstacle force and position.

    Integrate one segment at a time as obstacles are introduced or removed.
    Carry the final motor and glass state into the next segment so the
    recording remains continuous at obstacle boundaries.
    """
    voltage = np.zeros(count)
    for time_s, value in sorted(edges):
        voltage[_sample(time_s):] = value
    free = Scenario(obstacle_enabled=True, obstacle_position=parameters.travel, obstacle_stiffness=0.0)
    boundaries = [(0, free)]
    for start, end, obstacle in pinches:
        boundaries += [(_sample(start), Scenario(obstacle_enabled=True, obstacle_position=obstacle)),
                       (_sample(end), free)]
    boundaries.append((count - 1, None))
    current, force, position = (np.empty(count) for _ in range(3))
    state = np.asarray(_INITIAL_STATE)
    for (first, scenario), (last, _) in zip(boundaries, boundaries[1:]):
        if last <= first:
            raise ValueError("Randomized scenario intervals overlap")
        run = simulate_plant(voltage[first:last + 1], dt=1 / SAMPLE_RATE, initial=state,
                             scenario=scenario, parameters=parameters, substeps=_SUBSTEPS)
        segment = slice(first, last + 1)
        current[segment], force[segment] = run["current_a"], run["truth"][:, 5]
        position[segment] = run["state"][:, 2]
        state = run["state"][-1]
    return voltage, current, force, position


def _annotate(events, time, force, position):
    """Add measured positions, peak force and contact bounds to events in place.

    Snap times to the sample grid and measure each event over [start, end).
    Export one-based indices. Contact bounds are the first and last samples
    strictly above the contact threshold, or absent if none qualify.
    """
    for event in events:
        for key in ("start_time_s", "end_time_s"):
            event[key] = _sample(event[key]) / SAMPLE_RATE
        event["command_edges_s_and_closing_voltage_V"] = [
            [_sample(t) / SAMPLE_RATE, v] for t, v in event["command_edges_s_and_closing_voltage_V"]]
        first, end = _sample(event["start_time_s"]), _sample(event["end_time_s"])
        window = slice(first, end)
        peak = first + int(np.argmax(force[window]))
        contact = first + np.flatnonzero(force[window] > CONTACT_THRESHOLD_N)
        band = event["target_peak_force_band_N"]
        event.update({
            "start_sample_1based": first + 1,
            "end_sample_exclusive_1based": end + 1,
            "contact_start_time_s": float(time[contact[0]]) if contact.size else None,
            "contact_end_time_s": float(time[contact[-1]]) if contact.size else None,
            "contact_start_sample_1based": int(contact[0]) + 1 if contact.size else None,
            "contact_end_sample_1based": int(contact[-1]) + 1 if contact.size else None,
            "realized_peak_force_N": float(force[peak]),
            "peak_force_time_s": float(time[peak]),
            "peak_force_position_m": float(position[peak]),
            "position_start_m": float(position[first]),
            "position_end_m": float(position[end - 1]),
            "position_min_m": float(position[window].min()),
            "position_max_m": float(position[window].max()),
            "passes_target_band": None if band is None else bool(band[0] <= force[peak] <= band[1]),
        })


def generate_recording(output_folder, *, duration_s=600.0, seed=DEFAULT_SEED,
                       parameters=PlantParameters()):
    """Write ``data.data``, ``force.data`` and ``events.json`` to a new or empty folder.

    Duration must be at least 60 seconds and align to the 10 kHz grid. The
    nonnegative integer seed controls the open-loop schedule; no detector
    triggers a reversal. Force is simulated obstacle contact, not sensor data.

    Return the same metadata written to ``events.json``, including track hashes
    and realized event measurements. A run must pass the no-contact and
    full-travel checks and realize at least one event in every target band.
    """
    if (isinstance(duration_s, bool) or not np.isfinite(duration_s) or duration_s < 60
            or abs(duration_s * SAMPLE_RATE - round(duration_s * SAMPLE_RATE)) > 1e-6):
        raise ValueError(f"duration_s must be at least 60 s and align to the {SAMPLE_RATE / 1000:g} kHz grid")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    parameters.coefficients()
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Recording output folder must be empty: {folder}")

    duration = _sample(duration_s) / SAMPLE_RATE
    count = _sample(duration) + 1
    edges, pinches, events, groups = _schedule(duration, np.random.default_rng(seed))
    voltage, current, force, position = _simulate(count, edges, pinches, parameters)
    time = np.arange(count) / SAMPLE_RATE
    _annotate(events, time, force, position)

    pinch_events = [e for e in events if e["event_type"] == "pinch_contact_open_loop"]
    no_contact = [e for e in events if e["event_type"] != "pinch_contact_open_loop"]
    if any(e["realized_peak_force_N"] >= CONTACT_THRESHOLD_N for e in no_contact):
        raise RuntimeError("A no-contact event exceeded the contact annotation threshold")
    closing = [e for e in events if e["event_id"].startswith("full_travel_closing_")]
    opening = [e for e in events if e["event_id"].startswith("full_travel_opening_")]
    if (any(e["position_start_m"] > 0.01 or e["position_max_m"] < 0.39 for e in closing)
            or any(e["position_start_m"] < 0.39 or e["position_min_m"] > 0.01 for e in opening)):
        raise RuntimeError("A no-contact full-travel event did not span both endpoints")
    coverage = []
    for band in TARGET_BANDS_N:
        in_band = [e for e in pinch_events if tuple(e["target_peak_force_band_N"]) == band]
        passed = sum(e["passes_target_band"] for e in in_band)
        if not passed:
            raise RuntimeError(f"No pinch event realized within the {band[0]}-{band[1]} N band")
        coverage.append([band[0], band[1], len(in_band), passed])
    misses = [e for e in pinch_events if not e["passes_target_band"]]
    if misses:
        warnings.warn(f"{len(misses)} randomized pinch events missed their target bands: " + "; ".join(
            f"{e['event_id']} peak {e['realized_peak_force_N']:.2f} N, target "
            f"{e['target_peak_force_band_N'][0]}-{e['target_peak_force_band_N'][1]} N" for e in misses),
            RuntimeWarning, stacklevel=2)

    # Keep the original CSV rounding so the Studio tracks match the bundled runs.
    samples = (
        (float(f"{t:.9g}"), float(f"{i:.15g}"), float(f"{f:.15g}"), float(f"{v:.15g}"))
        for t, i, f, v in zip(time, current, force, voltage, strict=True)
    )
    write_tracks(folder, samples, mode="x")

    track_hashes = {}
    for name in (DATA_FILENAME, FORCE_FILENAME):
        digest = sha256()
        with (folder / name).open("rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        track_hashes[name] = digest.hexdigest()

    change = np.flatnonzero(np.r_[True, np.diff(voltage) != 0])
    annotation = {
        "schema_version": 3,
        "track_sha256": track_hashes,
        "duration_s": duration,
        "sample_rate_hz": SAMPLE_RATE,
        "sample_count": count,
        "schedule_strategy": ("Seeded constrained event schedule with shuffled force bands and randomized "
                              "obstacle positions, reversal times, switchback commands, stroke durations, "
                              "and gaps."),
        "random_seed": seed,
        "random_generator": "numpy.random.default_rng (PCG64)",
        "schedule_groups": groups,
        "tail_idle_duration_s": duration - events[-1]["start_time_s"]
        if events[-1]["event_type"] == "no_contact_idle" else 0.0,
        "scheduled_pinch_event_count": len(pinch_events),
        "pinch_events_in_target_band_count": len(pinch_events) - len(misses),
        "target_band_coverage_columns": ["low_N", "high_N", "planned_event_count", "realized_pass_count"],
        "target_band_coverage": coverage,
        "sample_index_base": 1,
        "closing_voltage_convention": ("ClosingVoltage(V) in data.data: positive for closing, negative for "
                                       "opening, zero when drive is off."),
        "force_source": "Synthetic plant obstacle-force truth in N.",
        "contact_annotation_threshold_N": CONTACT_THRESHOLD_N,
        "intervention_bypassed": True,
        "detector_used": False,
        "command_source": "Pre-scheduled open-loop voltage; no force- or detector-triggered action.",
        "randomization_used": True,
        "target_peak_force_bands_N": [list(band) for band in TARGET_BANDS_N],
        "peak_force_band_convention": "Lower-inclusive; upper-inclusive; contact threshold is separate.",
        "plant_model": "Tools/window_plant.py",
        "solver": {"method": "RK4", "step_s": 1 / SAMPLE_RATE, "substeps": _SUBSTEPS},
        "plant_parameters": asdict(parameters),
        "initial_state_current_velocity_position": list(_INITIAL_STATE),
        "command_edges": [{"time_s": float(time[i]), "closing_voltage_V": float(voltage[i]),
                           "sample_1based": int(i) + 1} for i in change],
        "events": events,
        "limitations": ("Synthetic recording. Forces are synthetic model truth, with no added sensor noise. "
                        "It demonstrates scenario coverage and annotation "
                        "alignment; it is not a detector validation set."),
    }
    with (folder / "events.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(annotation, file, indent=2, allow_nan=False)
        file.write("\n")
    return annotation


def main():
    """Generate one recording from CLI arguments and print a coverage summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_folder", type=Path, help="New or empty destination directory")
    parser.add_argument("--duration", type=float, default=600.0, help="Recording duration in seconds")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Nonnegative random seed")
    args = parser.parse_args()
    annotation = generate_recording(args.output_folder, duration_s=args.duration, seed=args.seed)
    print(f"Generated {annotation['duration_s']:.2f} s recording with "
          f"{annotation['scheduled_pinch_event_count']} pinch events "
          f"({annotation['pinch_events_in_target_band_count']} in target band) in {args.output_folder}")


if __name__ == "__main__":
    main()
