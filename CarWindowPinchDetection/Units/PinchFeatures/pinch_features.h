#pragma IMAGINET_INCLUDES_BEGIN
#include <stdint.h>
#include <stdbool.h> // Bool options are passed as true/false
#pragma IMAGINET_INCLUDES_END

#pragma IMAGINET_FRAGMENT_BEGIN "pinchfeatures_state_t"
// Followed in the handle by the moving-average ring (smoothing_samples floats)
// and the delta ring (delta_samples floats).
typedef struct {
	int32_t initialized;
	int32_t ma_count;
	int32_t ma_pos;
	int32_t delta_pos;
	float prev_current;
	float prev_bridge;
	float ma_sum;
	float reserved;
} pinchfeatures_state_t;
#pragma IMAGINET_FRAGMENT_END

#pragma IMAGINET_FRAGMENT_BEGIN "pinchfeatures_reset"
#pragma IMAGINET_FRAGMENT_DEPENDENCY "pinchfeatures_state_t"
static inline void pinchfeatures_reset(int8_t* restrict state_bytes)
{
	pinchfeatures_state_t* state = (pinchfeatures_state_t*)state_bytes;
	state->initialized = 0;
	state->ma_count = 0;
	state->ma_pos = 0;
	state->delta_pos = 0;
	state->prev_current = 0.0f;
	state->prev_bridge = 0.0f;
	state->ma_sum = 0.0f;
	state->reserved = 0.0f;
}
#pragma IMAGINET_FRAGMENT_END

#pragma IMAGINET_FRAGMENT_BEGIN "pinchfeatures_f32"
#pragma IMAGINET_FRAGMENT_DEPENDENCY "pinchfeatures_state_t"
// One input sample in, one feature vector out:
// output = [current, d_bridge_diff_dt, d_current_dt, current_smoothed, delta_current]
static inline void pinchfeatures_f32(
	const float* restrict input,
	int8_t* restrict state_bytes,
	float* restrict output,
	int current_channel, int voltage_channel, float freq,
	int smoothing_samples, int delta_samples, int invert_bridge, int normalize,
	float mean_0, float mean_1, float mean_2, float mean_3, float mean_4,
	float std_0, float std_1, float std_2, float std_3, float std_4)
{
	pinchfeatures_state_t* state = (pinchfeatures_state_t*)state_bytes;
	float* ma_buffer = (float*)(state_bytes + sizeof(pinchfeatures_state_t));
	float* delta_buffer = ma_buffer + smoothing_samples;

	float current = input[current_channel];
	float bridge = invert_bridge ? -input[voltage_channel] : input[voltage_channel];

	// The first sample has no predecessor, so its slopes are 0.
	if (!state->initialized) {
		state->prev_current = current;
		state->prev_bridge = bridge;
	}
	float d_current = (current - state->prev_current) * freq;
	float d_bridge = (bridge - state->prev_bridge) * freq;
	state->prev_current = current;
	state->prev_bridge = bridge;

	// Causal moving average; until the ring is full it averages the samples seen so far.
	if (state->ma_count < smoothing_samples) {
		state->ma_count++;
		state->ma_sum += current;
	} else {
		state->ma_sum += current - ma_buffer[state->ma_pos];
	}
	ma_buffer[state->ma_pos] = current;
	if (++state->ma_pos == smoothing_samples) {
		state->ma_pos = 0;
		// Re-sum once per lap so float32 rounding in the running sum cannot drift.
		float sum = 0.0f;
		for (int i = 0; i < smoothing_samples; i++) {
			sum += ma_buffer[i];
		}
		state->ma_sum = sum;
	}
	float smoothed = state->ma_sum / (float)state->ma_count;

	// Until delta_samples have passed, the rise is measured from the first smoothed value.
	if (!state->initialized) {
		for (int i = 0; i < delta_samples; i++) {
			delta_buffer[i] = smoothed;
		}
		state->initialized = 1;
	}
	float earlier = delta_buffer[state->delta_pos];
	delta_buffer[state->delta_pos] = smoothed;
	if (++state->delta_pos == delta_samples) {
		state->delta_pos = 0;
	}
	float delta = smoothed - earlier;

	if (normalize) {
		output[0] = (current - mean_0) / std_0;
		output[1] = (d_bridge - mean_1) / std_1;
		output[2] = (d_current - mean_2) / std_2;
		output[3] = (smoothed - mean_3) / std_3;
		output[4] = (delta - mean_4) / std_4;
	} else {
		output[0] = current;
		output[1] = d_bridge;
		output[2] = d_current;
		output[3] = smoothed;
		output[4] = delta;
	}
}
#pragma IMAGINET_FRAGMENT_END
