# Audio behavior

## Processing
- Waveform: float32 [channels, samples]; features: float32 [channels, frequency, frames]. Preserve axes, source data and finite values. Do not silently clip or truncate.
- Preprocessing order: trim (floor sample indices, exclusive end), channel selection/downmix (arithmetic mean), resample (rounded length), normalize (shared channel gain; silence handled explicitly).
- Waveform effects apply in the selected valid order. Feature extraction follows waveform effects; SpecAugment is last. The editor computes Log-Mel features for both players.

## Effects
- Speed perturbation: changes duration and pitch together, maintaining the output sample rate.
- Time stretch: changes duration while approximately preserving pitch (phase vocoder); transient artifacts possible.
- White noise: Gaussian noise; scale to the configured SNR or dBFS. In SNR mode leave silent channels unchanged.
- Room reverb: linear convolution with a room impulse response. Built-in presets are synthetic, deterministic; user RIR must be valid and nonzero. Preserve wet/dry and tail policies.
- FadeOutIn: choose waveform intervals and apply endpoint-inclusive linear ramps from 1 to 0 and back to 1, same envelope across channels. Length floor(ratio × stage sample count); uniformly sample inclusive valid starts with replacement; overlaps multiply; short intervals (<4 samples) skip explicitly. Preserve duration. The existing strong/research preset uses 16 intervals, ratio 0.02, probability 1; published reference constructor defaults differ (4, 0.03). See [paper](https://link.springer.com/article/10.1186/s13636-026-00451-8) and [reference implementation](https://github.com/mengkedalaigit/FadeOutIn/blob/main/perturb.py). Do not claim model-accuracy improvements.
- SpecAugment: masks time/frequency regions of Mel/Log-Mel features; shared mask positions across channels, fill per configured units. No exact waveform inverse. Save WAV and audio playback use the preceding waveform unchanged.

## Duration and training use
Accept 10-second decoded sources. Speed and stretch at rate r have natural length round(T/r) samples at unchanged output sample rate. Keep that result by default. Offer an explicit optional 10-second output policy: retain the first 10 × output sample rate samples or append zeros to that length. The preview uses the same policy. Apply length adjustment after waveform transformations, before exported features. Do not silently change annotations or split a recording and its derivatives across training/validation/test.
Start with modest rates (e.g. 0.9–1.1); expose validated rate controls. [Ko et al. (2015)](https://www.isca-archive.org/interspeech_2015/ko15_interspeech.pdf) studies speed perturbation; [Salamon & Bello (2017)](https://arxiv.org/pdf/1608.04363) studies time stretching. [Mengke & Mihajlik (2026)](https://link.springer.com/article/10.1186/s13636-026-00451-8) compares both methods and several others. Their task-specific findings do not establish optimal settings for all audio.

## Preview and export
Use the same source, configuration and fixed-seed context for candidate rendering and application. Do not depend on widget reruns or global random state. Use real arrays and physical coordinates for examples; compare shared frequency/color scales and preserve duration differences. Keep display gain separate from export. Edited playback and Save WAV must use the same rendered bytes, with errors and pending/stale results clearly unavailable. Save a new float32 WAV; never overwrite the original.

Use existing core/tests for details including rate, shapes, units, length rounding, FFT and mask behavior. Keep numerical regression tests even when the UI is redesigned.

## Studio format
The editor uses centered 1024-sample Hann windows, a 256-sample hop and 96 Slaney Mel bands. The canvas shows the channel mean in dB, with a shared −100 to +20 dB color range, Mel spacing labeled in kHz and seconds relative to each player. Color saturation affects display only. NPZ stores unaveraged float32 `logmel` [channel, band, frame], `seconds` and band centers `hz`. Masks fill with the feature minimum.

The JSON stores ordered settings, output rate and sample count, and the source key (file SHA-256, filename, duplicate index). Keep the same source key and seed to reproduce random draws. Synthetic Small Room and Large Room impulses use the output sample rate. Full tail preserves convolution length and trim tail keeps the incoming stage length. Float peaks above unity are retained and can clip on playback.
