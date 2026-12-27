# Blackbody Emission

Also called: Blackbody Emission Shader, Planckian Locus, Stefan-Boltzmann Blackbody

## Overview
Blackbody Emission is a volume rendering mode that converts a scalar temperature field (in Kelvin) into physically correct color and intensity, simulating incandescence [S1, unofficial]. It solves the problem of rendering realistic thermal radiation (e.g., fire, lava, hot gases) without manual artistic color grading [S1, unofficial]. It differs from the standard "Color" emission mode by enforcing physical laws (Planck's law) rather than allowing user-defined gradients [S1, unofficial]. It builds on [Planck Transfer Function](12024-planck-transfer-function.md), which sets up the spectral basis for this emission [S2, unofficial].

## How it works
**Inputs:**
*   Temperature grid $T(x,y,z)$ in Kelvin [S3, unofficial].
*   Blackbody Intensity scale factor (default $10^{-6}$ in Blender units) [S2, unofficial].

**Outputs:**
*   Spectral radiance $L_\lambda$ or RGB emission contribution per unit length [S2, unofficial].

**Data Structures:**
*   Temperature grid: Dense block of floats, aligned beside the NanoVDB density buffer [S3, unofficial].
*   Blackbody Lookup Table (LUT): 2048 entries, linear interpolation, covering 30 K to $10^6$ K, returning 0 below 30 K [S3, unofficial].

**Steps:**
1.  **Clamp Check:** If temperature $T \le 0$ K, emission is 0 [S2, unofficial].
2.  **Radiance Calculation:** Compute the blackbody radiance using the Stefan-Boltzmann law scaled by the Planck function's spectral distribution:
    $$ L = \frac{\text{STEFAN\_BOLTZMANN} \cdot T^4}{\pi} \times \text{BLACKBODY\_UNIT} \times \text{blackbody}(T) $$
    Where:
    *   $\text{STEFAN\_BOLTZMANN}$ is the Stefan-Boltzmann constant [S2, unofficial].
    *   $\text{BLACKBODY\_UNIT} = 10^{-6}$ (Blender's intensity scale) [S2, unofficial].
    *   $\text{blackbody}(T)$ is the normalized spectral distribution derived from the Planck function, convolved with the observer's color matching functions (CMF) [S2, unofficial][S3, unofficial].
3.  **Sampling:** During spectral delta tracking, at each tentative collision point within the medium:
    *   Evaluate $T$ at the hit position.
    *   Compute $L$ using the formula above.
    *   Multiply $L$ by the weight accumulated to that point [S2, unofficial].
    *   Add the result to the pixel's color buffer [S2, unofficial].
4.  **GPU Implementation (Optional Variant):**
    *   Build a luminance-normalized Planck LUT at runtime from the CIE 1931 CMF $\bar{y}$ [S3, unofficial].
    *   Upload the LUT to GPU memory lazily when a blackbody medium is detected [S3, unofficial].
    *   Evaluate the blackbody term in `gpu_gridVolumeTrack` under the `HasGridVolume` axis, gated identically to the CPU `BoundedMedium::emissionAt` [S3, unofficial].

**Pitfalls:**
*   **Precision/NaN:** On CPU, using a float normalizer for temperatures between 25 K and 140 K can cause overflow/underflow, resulting in NaN. This is fixed by using a shared LUT evaluated in log space [S3, unofficial].
*   **Unit Length:** Emission is per unit length, not scaled by density. Do not multiply by density again [S2, unofficial].
*   **No NEE:** No Next Event Estimation is used for emitting volumes; light arrives solely through the tracking process [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

STEFAN_BOLTZMANN = 5.670374419e-8
BLACKBODY_UNIT = 1e-6
LUT_SIZE = 2048
LUT_MIN_K = 30.0
LUT_MAX_K = 1e6

def build_blackbody_lut():
    """Builds a normalized Planck spectral distribution LUT."""
    lut = [0.0] * LUT_SIZE
    for i in range(LUT_SIZE):
        T = LUT_MIN_K + (LUT_MAX_K - LUT_MIN_K) * i / (LUT_SIZE - 1)
        # Sources do not specify the exact spectral convolution with CMF; 
        # standard normalized Planck spectral distribution evaluation is used. [G]
        # Simplified normalized Planck approximation for demonstration
        lut[i] = 1.0 / (math.exp(1.4388e-2 / T) - 1)
    max_val = max(lut)
    return [v / max_val for v in lut]

BLACKBODY_LUT = build_blackbody_lut()

def blackbody(T: float) -> float:
    """Returns normalized spectral distribution factor for temperature T."""
    if T <= LUT_MIN_K:
        return 0.0
    if T >= LUT_MAX_K:
        return BLACKBODY_LUT[-1]
    idx = (T - LUT_MIN_K) / (LUT_MAX_K - LUT_MIN_K) * (LUT_SIZE - 1)
    i = int(idx)
    w = idx - i
    return BLACKBODY_LUT[i] * (1 - w) + BLACKBODY_LUT[min(i + 1, LUT_SIZE - 1)] * w

def compute_blackbody_emission(T: float, blackbody_unit: float = BLACKBODY_UNIT) -> float:
    """Compute blackbody radiance per unit length for a given temperature."""
    if T <= 0.0:
        return 0.0
    radiance = (STEFAN_BOLTZMANN * T**4 / math.pi) * blackbody_unit * blackbody(T)
    return radiance
```

## Subtopics

### GPU Blackbody Volume Emission
A runtime-built, luminance-normalized Planck function lookup table evaluated in log space, used for GPU volume emission [S3, unofficial]. It replaces a CPU defect where `normalizedPlanck` returned NaN for temperatures 25–140 K due to float normalizer overflow [S3, unofficial]. It uses a 2048-entry table with linear interpolation, returning 0 for temperatures below 30 K [S3, unofficial]. It achieves <0.05% error across 60.5 K to 6543.2 K, correcting a previous per-kelvin memo fix that caused 7% step errors [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample for LUT evaluation [S3, unofficial].
*   **Memory Complexity:** $O(N)$ for temperature grid storage, plus 2048 floats for the LUT [S3, unofficial].
*   **Performance:** Verified on RTX 5070 Ti with CIE 1931 2° observer [S3, unofficial]. Test verification confirms 1500 K at intensity 2 matches the derived number, and 0 K matches 0 [S2, unofficial].
*   **Strengths:** Physically accurate color for thermal sources; no manual color grading needed [S1, unofficial].
*   **Limitations:** Limited to blackbody-like emitters; cannot easily simulate non-thermal emission (e.g., fluorescence) without artistic deviation [S1, unofficial].
*   **When to use:** Rendering fire, lava, or hot gases where physical accuracy is desired [S1, unofficial].
*   **When not to use:** When artistic control over color is preferred over physical accuracy [S1, unofficial].

## Background
Originated in Blender's volume rendering system, specifically within the "Principled Volume" and "Blackbody" emission modes [S2, unofficial]. It was further optimized for GPU execution in the Astroray engine to fix precision issues and improve parity with CPU rendering [S3, unofficial]. The method relies on the Stefan-Boltzmann law and Planck's law of blackbody radiation [S2, unofficial].

## Sources
[S1] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)
[S2] feat(media): volumes varying from point to point, tracked under a per-instance majorant, with their emission, on OptiX and Vulkan, https://github.com/arbobendik/FlexCudaPT/pull/91, fetched 2026-11-08 (unofficial)
[S3] Batch Q — #828 GPU blackbody + grid cache; pkg271 volume passes/volume_bounces/corpus/headless; #833 (reported), https://github.com/HendrikGC02/Astroray/pull/838, fetched 2026-10-31 (unofficial)
