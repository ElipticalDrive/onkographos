# Quantization Functions

Also called: Quantize10, Quantize7, Quantize9

## Overview
Quantization functions map continuous floating-point values to discrete integer representations to enable storage or transmission via standard codecs [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** Floating-point values $x$ [S1, unofficial].
*   **Output:** Quantized integer values mapped to a target bit-depth range [S1, unofficial].

### Data Structures
Not given in the sources.

### Steps and Formulas
1.  **Half-Precision Conversion:** Convert the input floating-point value $x$ to half-precision (float16) [S1, unofficial].
2.  **Scaling and Quantization:** Scale the half-precision value and divide by 32767 to map it to the target integer range [S1, unofficial].
    $$
    \text{Quantized} = \frac{\text{Half}(x) \times \text{Scale}}{32767}
    $$
    where $\text{Half}(x)$ is the half-precision representation of $x$, and $\text{Scale}$ is 128, 512, or 1024 for 7, 9, or 10-bit quantization respectively [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quantize(x: float, bits: int) -> int:
    """
    Quantize a float value to 7, 9, or 10-bit integer representation.
    x: input float value
    bits: target bit depth (7, 9, or 10)
    """
    scales = {7: 128, 9: 512, 10: 1024}
    if bits not in scales:
        raise ValueError("Bits must be 7, 9, or 10")
    scale = scales[bits]
    # Convert to half-precision (float16)
    half_val = float_to_half(x)
    quantized = int((half_val * scale) / 32767)
    return quantized

def float_to_half(val: float) -> float:
    """Standard half-precision conversion."""
    import struct
    packed = struct.pack('>e', val)
    return struct.unpack('>e', packed)[0]
```

### Parameters
*   **Bit Depth:** 7, 9, or 10 bits [S1, unofficial].
*   **Scale Factor:** 128 for 7-bit, 512 for 9-bit, 1024 for 10-bit [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision Loss:** Converting to half-precision and scaling to lower bit-depths may introduce rounding artifacts if the dynamic range exceeds the target capacity [G].
*   **Out of Range:** Values outside the representable range of the half-precision format or the target bit-depth will be clipped or wrapped depending on implementation [G].

## Subtopics

### Amplitude-Only Hologram Quantization
A method to generate an amplitude-only hologram $H$ by quantizing the real part of the object wave $O$, normalized between -1 and +1, using a uniform mid-rise quantizer $Q$ with $L$ discrete levels [S2]. It is chosen when energy efficiency is critical for holographic displays [S2]. It differs from standard scalar quantization by using a specific clipping parameter $\Delta$ to balance granular and overload distortions [S2].
*   **Formula:**
    $$
    Q(X, L, \Delta) = 
    \begin{cases} 
    0 & \text{if } X < -\Delta \\
    \frac{(X + \Delta)L}{2\Delta} & \text{if } -\Delta \le X < \Delta \\
    L - 1 & \text{otherwise}
    \end{cases}
    $$
    [S2]
*   **Parameters:**
    *   $L$: Number of discrete quantization levels. Typical value: 256 [S2].
    *   $\Delta$: Input quantizer range clipping value. Typical value: 0.4 [S2]. Controls the balance between energy efficiency and image quality [S2].
*   **Pitfall:** Increasing $\Delta$ improves imaging quality (PSNR/SSIM) but decreases energy efficiency [S2]. At $\Delta = 0.5$, energy efficiency drops to 1.4% for amplitude holograms [S2].

### Bit Depth Conversion with Windowing
Converting 16-bit input data to 8-bit output during resampling, using a defined intensity window to preserve relevant contrast [S3, unofficial]. It is used in medical imaging (e.g., dry bone scans) where the signal range is well-defined [S3, unofficial]. It differs from general quantization by recording the window (min/max or percentile) in metadata for accurate dequantization [S3, unofficial].
*   **Steps:**
    1.  Perform interpolation in floating-point precision [S3, unofficial].
    2.  Map the floating-point result to the output bit depth using the recorded window [S3, unofficial].
*   **Comparison:** 8-bit is sufficient for dry bone because the signal range (26k-36k) maps well to 8-bit steps without losing real data, whereas contrast-stained scans retain 16-bit to preserve lower-intensity details [S3, unofficial].
*   **Pitfall:** Rounding error for 0-40,000 to 8-bit is ~45 grey levels (RMS), against 1678 grey levels of natural variation in bone [S3, unofficial].

### Low-Bit Quantization and Clipping
Reducing memory usage by using lower bit-depth representations (e.g., 16-bit half-floats instead of 32-bit floats) for attributes that do not require high precision [S4]. In SOG, the authors clip various attribute ranges, including RGB, opacity, and spherical harmonics, based on percentile thresholds to ensure consistent normalization across models [S4]. After clipping, they quantize these attributes by rounding to the nearest value within predefined linear ranges $q$, with $q = 2^{14}$ for coordinates, $q = 2^6$ for scale/opacity/rotation, and $q = 2^5$ for SH [S4]. Fan et al. quantize selective Spherical Harmonics, position, shape, rotation, and opacity attributes [S4]. Remaining storage is reduced by packing attributes using codecs like LZ77 or JPEG XL [S4].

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
