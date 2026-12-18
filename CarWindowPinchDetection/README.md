# Car Window Pinch Detection

## Overview - Use-Case

This [DEEPCRAFT Studio](https://softwaretools.infineon.com/assets/com.ifx.tb.tool.deepcraftstudio)
accelerator explores whether motor current and bridge voltage can distinguish a
pinch during power-window closing from normal operation. It uses supervised
learning to train one-dimensional convolutional classifiers (Conv1D) on
simulated recordings. The two classes are `pinch` and background (`unlabeled`).
Force is used to create reference labels, not as a model input.


## Project Contents

| Path | Contents |
| --- | --- |
| [CarWindowPinchDetection.improj](./CarWindowPinchDetection.improj) | Studio project with preprocessing, Conv1D model definitions, and session assignments. |
| [Data/](./Data/) | Studio signal and label tracks, sessions, and event metadata for training, validation, and test runs. |
| [Models/](./Models/) | Trained models, their predictions, and generated Edge code. |
| [Tools/](./Tools/) | Window simulator, CSV converter for Studio signal tracks, and force-based label generator. |
| [Units/](./Units/README.md) | Custom preprocessing unit `PinchFeatures` with Python and C implementations. |



## Simulator

The simulator has two parts. [`window_plant.py`](./Tools/window_plant.py) is a
simplified motor-and-glass plant: it models electrical current and mechanical
position and velocity, including direction-dependent friction, seal and
end-stop loads, and optional obstacle contact. Its parameters and operating
scenario can be varied, and the plant returns simulated contact force alongside
the motor signals.

[`generate_recording.py`](./Tools/generate_recording.py) runs the plant at
10 kHz and creates a reproducible schedule of window operations from a seed.
It writes the current and closing-voltage `data.data` track, a separate
`force.data` reference track, and `events.json` with the seed, plant settings,
command changes, and event measurements. The schedule is open-loop: commands
are set in advance, so no pinch detector or automatic reversal is being tested.
Force is simulated plant output, not a sensor measurement. These recordings
demonstrate the data and preprocessing workflow; they are not real-vehicle data
or evidence that a detector is safe or effective.

## Quick Start

1. Open [CarWindowPinchDetection.improj](./CarWindowPinchDetection.improj) in
   DEEPCRAFT Studio. The custom preprocessing unit was verified with Studio 5.17.
2. Open the [example training session](./Data/train/run_001/run_001.imsession)
   and compare the current, voltage, and force traces with the `pinch` labels.
   Use the `data` and `label` tracks for training.

## Sensors & Data

- **Coverage and attribution:** The dataset contains 26 two-minute simulated
  runs: 20 training, 4 validation, and 2 test. Each run's `events.json`
  records its seed and plant parameters. No real vehicle recordings are
  included. This project folder does not specify dataset licensing terms;
  confirm applicable permissions before redistributing the data or using it
  commercially.
- **Model input:** Signed motor current (A) and closing voltage (V), sampled
  together at 10 kHz. Closing voltage is bridge N minus bridge P. Each
  `data.data` track stores timestamps followed by current and closing voltage.
- **Preprocessing:** The default unit standardizes five causal features: raw
  current, bridge-voltage slope, current slope, a 5 ms current moving average,
  and the change in that average over 50 ms.
- **Window size and stride:** [CarWindowPinchDetection.improj](./CarWindowPinchDetection.improj)
  configures `[600, 5]` windows (600 samples by five features) with a stride of
  500 data points. Since the stride counts values across all five features,
  this advances 100 timestamps. At 10 kHz, each window covers 60 ms and
  successive windows start 10 ms apart.
- **Reference labels:** `force.data` stores simulated contact force in newtons.
  We keep it as a reference track so readers can verify how the pinch labels
  were derived. The force samples are not inputs to the model during training
  or inference.
  The labeling rule marks at most one `pinch` interval per force cycle: from the
  first crossing of 60 N to 70 N, or to the cycle's peak if it never reaches
  70 N. These thresholds define the dataset labels, not safety limits.

### Window operations in each recording

Each file is a continuous time series with several operations, not a clip of
one pinch. The simulator mixes four types of window operation:

| Operation | What happens in the recording |
| --- | --- |
| Full travel without an obstacle | The glass travels all the way up to close and all the way down to open. Each direction is logged as a separate stroke. |
| Reversal without an obstacle (switchback) | The glass starts closing, then reverses partway up without hitting anything. This gives the model examples of direction changes that are not pinches. |
| Obstacle contact during closing | The glass presses against a simulated obstacle, then reverses on a preset schedule. The reversal is not triggered by force or by a detector. Each run schedules 12 contact events, with varying obstacle positions and target peak forces. |
| Idle or coast | The motor is not driven. Pauses separate operations, and each run ends with an idle interval. |

For example, the [first training run's event log](./Data/train/run_001/events.json)
lists eight full-travel strokes, five switchbacks, 12 obstacle contacts, and a
final idle interval. The event log records when commands change, when contact
occurs, and the peak force. Not every contact becomes a `pinch` label:
lower-force contacts can appear in the event log without meeting the labeling
rule above.

The Studio `data.data` track stores time, motor current, and closing voltage
(positive for closing, negative for opening, zero when drive is off).
`force.data` stores time and contact force. The event log gives the position
at key points in each operation; the Studio tracks do not include a
sample-by-sample position or velocity trace. Raw simulator CSVs are not
included. CSV names and hashes in the bundled event logs are retained as
historical provenance.

Position and velocity are also available from the simulator. The
[plant model](./Tools/window_plant.py) returns both for every sample, but the
[generator](./Tools/generate_recording.py) only writes current, closing
voltage, and force to the Studio tracks. Saving position or velocity as well
requires a change to the generator.

## Adding More Data

### Generate a simulator run

From the folder containing the Studio project, run these PowerShell commands
with Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\Tools\requirements.txt
.\.venv\Scripts\python.exe .\Tools\generate_recording.py .\Data\train\run_027 --duration 120 --seed 10001
```

The [generator](./Tools/generate_recording.py) writes `data.data`, `force.data`,
and `events.json` directly to a new or empty folder, without an intermediate
CSV. The example writes a copy of the first training run's signal tracks to
`run_027` for comparison. Use a new seed before adding a run to the dataset.

- **`--duration`** sets the length in seconds. Use `120` to match the bundled
  runs. The default is `600`; the minimum is `60`, and the duration must
  align with the 10 kHz sample grid. A 120-second run has 1,200,001 samples
  per track, including both endpoints.
- **`--seed`** is a nonnegative integer that makes the operation schedule
  repeatable for the same duration. Changing it varies obstacle positions,
  reversal timing, stroke durations, and pauses. For additional data, choose
  a seed not already used by a bundled run (see `random_seed` in each run's
  `events.json`).
- **`events.json`** records the seed, command changes, contact intervals,
  target and resulting peak forces, and checksums for both Studio tracks.
  Use it to review the run before labeling it in Studio.

The seeded schedule contains one group per complete minute of requested
duration. Groups are scheduled sequentially; each contains a no-contact
full-travel stroke, six open-loop pinch events with the force bands 10-30,
30-50, 50-70, 70-100, 100-150 and 150-200 N in shuffled order, and one or two
no-contact switchbacks. Remaining time is filled with random full-travel
strokes and switchbacks. Target force, obstacle position, reversal time,
switchback voltages and durations and gaps are randomized. Commands are
pre-scheduled open-loop voltages; detector and intervention are bypassed, and
no force- or detector-triggered action occurs. No-contact intervals use a
zero-stiffness obstacle.

Generation fails if a no-contact event reaches 5 N, full travel is not reached
or no event lands in a band; individual band misses are annotated and warned
about. Reversal schedules were tuned against the generic plant, so an
occasional band miss is expected.

### Convert an existing CSV (optional)

For an external CSV with `time_s`, `current_A`, `force_N`, `bridge_P_V`, and
`bridge_N_V` columns, run the [converter](./Tools/format_data.py):

```powershell
python .\Tools\format_data.py .\recordings\bench\recording.csv
```

The converter needs no extra packages and writes or replaces `data.data` and
`force.data` beside the CSV. Pass the file explicitly: with no arguments the
converter searches the project's `Data` folder recursively. Neither script
creates labels or registers a session in Studio.

### Generate labels from force (optional)

The [label generator](./Tools/generate_labels.py) applies the labeling rule
from [Sensors & Data](#sensors--data) with a force range you choose. Each
force cycle gets at most one `pinch` label, from the first crossing of `LOW` to
`HIGH`, or to the cycle's peak if it never reaches `HIGH`:

```powershell
python .\Tools\generate_labels.py --force-range 60 70
python .\Tools\generate_labels.py --force-range 55 70 --label-file label2.label .\Data\train\run_027
```

- **`--force-range LOW HIGH`** (required) sets the thresholds in newtons.
- **`--label-file`** names the file written beside each `force.data`; the
  default is `label.label`. An existing file is overwritten, and a missing one
  is created. `.label` is appended if the name has no such extension.
- **`--reset-force`** sets the force below which a new cycle can start. The
  default is 10 N below `LOW`, but not below `LOW / 2`.
- With no paths, every `force.data` under the project's `Data` folder is
  labeled.

The script only needs the Python standard library. It does not edit
`.imsession` files; add a new label file name to the session as a label track
before reviewing it in Studio.

## Steps to Production

1. Collect representative bench data across motors, window mechanisms, supply
   voltages, temperatures, and wear levels. Include hard negatives that can
   resemble a pinch electrically, such as seal loading, end stops, guide
   friction, and reversals without contact.
2. Hold out complete runs and hardware units from both training and validation.
   Measure missed pinch events, false reversals per closing cycle, and
   time to detection, not just window-level accuracy.
3. Validate end-to-end response on the target hardware, including sensing,
   preprocessing, inference, and actuator response. Verify contact force,
   fault handling, and independent safety controls against applicable
   requirements before considering vehicle use.
