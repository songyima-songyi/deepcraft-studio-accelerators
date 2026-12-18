# Custom preprocessing units

| Unit | Channels | Input read |
| --- | --- | --- |
| [Pinch Features](#pinch-features-pinchfeatures) | 5: current, bridge-voltage slope and three current features | current and closing voltage |

## Pinch Features (`PinchFeatures/`)

Turns every 10 kHz `[Current(A), ClosingVoltage(V)]` sample into the five causal features of the pinch
detector, standardized per channel:

| Channel | Feature | Definition |
| --- | --- | --- |
| 0 | `current` | raw current (A) |
| 1 | `d_bridge_diff_dt` | slope of the bridge voltage P - N = -ClosingVoltage (V/s) |
| 2 | `d_current_dt` | slope of the current (A/s) |
| 3 | `current_5ms` | causal moving average of the current over 5 ms (50 samples) |
| 4 | `delta_current_50ms` | `current_5ms` now minus `current_5ms` 50 ms (500 samples) ago |

Slopes are sample-to-sample differences times the sample rate (0 for the first sample). Until a window
has filled, the moving average uses the samples seen so far and the 50 ms rise is measured from the
first sample. The unit works on the continuous stream, so place it **before** the Sliding Window: the
moving average and the 50 ms history carry over from one 60 ms model window to the next.

| File | Contents |
| --- | --- |
| `PinchFeatures.imunit` | Unit definition: options, contracts, state handle, Init/SoftReset |
| `pinch_features.h` | C implementation, used by Studio's generated model and on the device |
| `pinch_features.py` | Python implementation: processes a whole recording at once (time on axis 0), like the library's filter units |

### Add it to `PinchDetection.improj`

1. Register the folder: add this block right after the `<Job ... />` line (or add the folder to
   the project's unit library in Studio):

   ```xml
   <UnitLibrary>
     <Directory>Units/PinchFeatures</Directory>
   </UnitLibrary>
   ```

2. Put the unit first in the preprocessor, change the Sliding Window to 5 channels, and set
   `outshape="[600,5]"`. Scale the Sliding Window **stride** by 5 too. It counts data points, not
   samples, so stride 500 hops 100 samples (10 ms). Stride 100 would hop only 20 samples (2 ms) and
   create five times as many windows, which can exceed Studio's 50 GB training data limit:

   ```xml
   <Preprocessor inshape="[2]" intype="Float32" infreq="10000" outshape="[600,5]" outtype="Float32">
     <Unit id="PinchDetection.Units.PinchFeatures">
       <Argument param="input" type="String">data</Argument>
       <Argument param="current_channel" type="Int32">0</Argument>
       <Argument param="voltage_channel" type="Int32">1</Argument>
       <Argument param="smoothing_seconds" type="Double">0.005</Argument>
       <Argument param="delta_lag_seconds" type="Double">0.05</Argument>
       <Argument param="invert_bridge" type="Boolean">True</Argument>
       <Argument param="normalize" type="Boolean">True</Argument>
       <Argument param="output" type="String">data</Argument>
     </Unit>
     <Unit id="Core.Queues.SlidingWindow">
       ...
       <Argument param="window_shape" type="Shape">[600,5]</Argument>
       <Argument param="stride" type="Int32">500</Argument>
       ...
     </Unit>
   </Preprocessor>
   ```

   In Studio the unit is listed under **Signal Processing > Pinch Detection > Pinch Features**.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| Current Channel / Voltage Channel | 0 / 1 | Input indices of the current and the closing voltage |
| Smoothing Window (seconds) | 0.005 | Length of the moving average (channel 3) |
| Delta Lag (seconds) | 0.05 | How far back channel 4 compares the moving average |
| Bridge Is -Voltage | on | Negate the voltage before the slope, giving d(P - N)/dt |
| Normalize | on | Output `(x - mean_k) / std_k` per channel |

## Normalization statistics

`mean_k`/`std_k` are not options: they are fixed values (`<Expression>`s) inside the unit's
`.imunit`, so they don't clutter the unit in Studio and the project file can't hold stale copies.
The values below were computed with the default feature settings from all 20 `Data/train`
recordings at 10 kHz (24,000,020 samples, population standard deviation). If the training data or
feature settings change, recompute the statistics using only the training recordings and update
the expressions in `PinchFeatures.imunit` before training.

| Channel | Feature | Mean | Standard deviation |
| --- | --- | ---: | ---: |
| 0 | `current` | -1.8378462042729096 | 5.2400065719859281 |
| 1 | `d_bridge_diff_dt` | 0.000000013888029605052096 | 993.95751340367963 |
| 2 | `d_current_dt` | -0.000038427617818202159 | 243.44409615279804 |
| 3 | `current_5ms` | -1.8378460797341329 | 5.2346082201791679 |
| 4 | `delta_current_50ms` | -0.0000025995550096798289 | 1.2236424960071985 |


