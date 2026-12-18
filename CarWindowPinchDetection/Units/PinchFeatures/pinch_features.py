#pragma IMAGINET_INCLUDES_BEGIN
import numpy as np
#pragma IMAGINET_INCLUDES_END

#pragma IMAGINET_FRAGMENT_BEGIN "pinch_features"


def pinch_features(input, output, current_channel, voltage_channel, freq,
                   smoothing_samples, delta_samples, invert_bridge, normalize,
                   mean_0, mean_1, mean_2, mean_3, mean_4,
                   std_0, std_1, std_2, std_3, std_4):
    # Like the library filter units, this processes a whole recording at once
    # (time along axis 0); the C implementation streams the same values sample by sample.
    x = np.asarray(input, dtype=np.float32)
    x = x.reshape(-1, x.shape[-1])
    fs = np.float32(freq)

    current = x[:, int(current_channel)]
    bridge = x[:, int(voltage_channel)]
    if invert_bridge:
        bridge = -bridge

    d_current = np.diff(current, prepend=current[:1]) * fs
    d_bridge = np.diff(bridge, prepend=bridge[:1]) * fs

    cumulative = np.concatenate(([0.0], np.cumsum(current, dtype=np.float64)))
    ends = np.arange(1, len(current) + 1)
    starts = np.maximum(0, ends - int(smoothing_samples))
    smoothed = ((cumulative[ends] - cumulative[starts]) / (ends - starts)).astype(np.float32)

    lag = int(delta_samples)
    earlier = np.full_like(smoothed, smoothed[0])
    earlier[lag:] = smoothed[:max(len(smoothed) - lag, 0)]
    delta = smoothed - earlier

    features = np.stack([current, d_bridge, d_current, smoothed, delta], axis=-1)
    if normalize:
        mean = np.array([mean_0, mean_1, mean_2, mean_3, mean_4], dtype=np.float32)
        std = np.array([std_0, std_1, std_2, std_3, std_4], dtype=np.float32)
        features = (features - mean) / std
    np.copyto(output, features.reshape(np.shape(output)))

#pragma IMAGINET_FRAGMENT_END
