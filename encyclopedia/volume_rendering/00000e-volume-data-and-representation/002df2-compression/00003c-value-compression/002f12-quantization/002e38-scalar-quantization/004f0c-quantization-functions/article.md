# Quantization Functions

Also called: Quantize10, Quantize7, Quantize9

## Overview
Quantization functions convert continuous floating-point values to discrete integer representations for storage or transmission. Builds on [Scalar Quantization](5726-scalar-quantization.md). This family encompasses specialized variants for standard codec compatibility, holographic displays, medical imaging resampling, and 3D Gaussian splatting compression. It differs from uniform quantization by employing adaptive clipping, windowing, or channel-packing strategies tailored to specific downstream codecs or display hardware [S2][S3, unofficial][S4].

## How it works
### Inputs and Outputs
Not given in the sources.

### Data Structures
Not given in the sources.

### Steps and Formulas
Not given in the sources.

### Pseudocode
# Not given in the sources.

### Parameters
Not given in the sources.

### Edge Cases and Pitfalls
Not given in the sources.

## Subtopics

### Amplitude-Only Hologram Quantization
A method to generate an amplitude-only hologram by quantizing the real part of the object wave, normalized between -1 and +1, using a uniform mid-rise quantizer with $L$ discrete levels [S2]. It sets itself apart from standard scalar quantization by using a specific clipping parameter $\Delta$ to balance granular and overload distortions [S2]. It is chosen for holographic near-eye displays where a compromise between energy efficiency and image quality is required [S2].
*   **Formula:** $Q(X, L, \Delta) = 0$ if $X < -\Delta$; $\frac{(X + \Delta)L}{2\Delta}$ if $-\Delta \le X < \Delta$; $L - 1$ otherwise [S2].
*   **Parameters:** $L$: Number of discrete quantization levels. Typical value: 256 [S2]. $\Delta$: Input quantizer range clipping value. Typical value: 0.4 [S2].
*   **Pitfall:** Increasing $\Delta$ improves imaging quality (PSNR/SSIM) but decreases energy efficiency [S2]. At $\Delta = 0.5$, energy efficiency drops to 1.4% for amplitude holograms [S2].

### Bit Depth Conversion with Windowing
Converting 16-bit input data to 8-bit output during resampling, using a defined intensity window to preserve relevant contrast [S3, unofficial]. It sets itself apart from general quantization by recording the window (min/max or percentile) in metadata for accurate dequantization [S3, unofficial]. It is chosen for medical imaging pipelines like dry bone scans where the signal range is well-defined and 8-bit steps do not lose real data [S3, unofficial].
*   **Steps:** Perform interpolation in floating-point precision [S3, unofficial]. Map the floating-point result to the output bit depth using the recorded window [S3, unofficial].
*   **Comparison:** 8-bit is sufficient for dry bone because the signal range (26k-36k) maps well to 8-bit steps without losing real data, whereas contrast-stained scans retain 16-bit to preserve lower-intensity details [S3, unofficial].
*   **Pitfall:** Rounding error for 0-40,000 to 8-bit is ~45 grey levels (RMS), against 1678 grey levels of natural variation in bone [S3, unofficial].

### Low-Bit Quantization and Clipping
Reducing memory usage by using lower bit-depth representations (e.g., 16-bit half-floats instead of 32-bit floats) for attributes that do not require high precision [S4]. It sets itself apart from generic quantization by clipping attribute ranges based on percentile thresholds for consistent normalization, then quantizing by rounding to the nearest value in predefined linear ranges [S4]. It is chosen for 3D Gaussian splatting compression to reduce storage before codec-based packing [S4].
*   **Steps:** Clip attribute ranges (RGB, opacity, SH) based on percentile thresholds for consistent normalization, then quantize by rounding to nearest value in predefined linear ranges [S4]. Quantize selective Spherical Harmonics, position, shape, rotation, and opacity attributes [S4]. Reduce remaining storage by packing attributes using codecs like LZ77 or JPEG XL [S4].
*   **Parameter:** Quantization step $q$ values: $q=2^{14}$ for coordinates, $q=2^6$ for scale/opacity/rotation, $q=2^5$ for SH [S4].

### [Quantization and Packing for Standard Codecs](17894-quantization-and-packing-for-standard-codecs.md)
This method maps multichannel floating-point feature planes to fixed-precision integer canvases compatible with standard image and video codecs (e.g., JPEG, AV1). It solves the incompatibility between neural volume representations (which output high-dimensional, continuous tensors) and standard compression pipelines (which expect 1- or 3-channel, fixed-bit-depth images). It sets itself apart from generic quantization by explicitly coupling the numerical range mapping with spatial channel packing strategies designed to minimize cross-channel mixing artifacts during codec encoding.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources

[S1] Real-time BC6H compression on GPU, https://github.com/knarkowicz/GPURealTimeBC6H, fetched 2026-10-27 (unofficial)
[S2] Holographic Near-eye Display with Real-time Embedded Rendering, https://doi.org/10.1145/3610548.3618179, fetched 2026-10-28
[S3] Reorient + crop at full resolution: block-wise resampling, interpolation choice, output bit depth, https://github.com/muratmaga/omezarr-converter/issues/1, fetched 2026-10-27 (unofficial)
[S4] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
