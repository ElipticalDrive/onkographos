# Shutter Miscalibration Correction

Also called: Camera Shutter Speed Miscalibration Correction, Multi-exposure training, Per-color-channel scaling, Shutter miscalibration compensation, Variable Exposure Training

## Overview
Shutter Miscalibration Correction is a training-time radiometric self-calibration technique that compensates for sensor-specific color channel mismatches when processing images with varying shutter speeds [S1, S2]. It addresses the problem where the relationship between exposure time and recorded intensity decays at different rates per color channel, a phenomenon distinct from simple black-level offsets [S2]. Unlike [Exposure Correction Strategy](8760-exposure-correction-strategy.md), which typically handles global exposure scaling, this method applies learned, per-channel scaling factors to correct for non-linear sensor response artifacts inherent in raw data capture [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Rendered color values $\hat{y}$ in linear RGB space and the corresponding shutter speed $t_i$ for each training image $i$ [S1].
*   **Output:** Corrected color values $\tilde{y}$ ready for loss computation or display [S1].

**Data Structures:**
*   **Learned Parameters ($\beta$):** A set of scaling factors indexed by color channel $c \in \{R, G, B\}$ and unique shutter speed $t_i$ [S1]. The structure is effectively a lookup table or embedding where $\beta^c_{t_i}$ is the scalar factor for channel $c$ at speed $t_i$ [S1].

**Steps:**
1. For each training sample $i$ with shutter speed $t_i$:
2. For each color channel $c$:
    a. Retrieve the rendered linear RGB value $\hat{y}^c_i$ [S1].
    b. Retrieve the learned scaling factor $\beta^c_{t_i}$ [S1].
    c. Compute the scaled value: $v^c_i = \hat{y}^c_i \cdot t_i \cdot \beta^c_{t_i}$ [S1].
    d. Clamp the result to the maximum representable value (1.0 for normalized linear space): $\tilde{y}^c_i = \min(v^c_i, 1)$ [S1].
3. The vector $\tilde{y}_i$ is used for loss calculation against the reference image [S1].

**Formulas:**
The final output color for the $c$-th channel of the $i$-th image is defined as [S1]:
$$ \tilde{y}^c_i = \min(\hat{y}^c_i \cdot t_i \cdot \beta^c_{t_i}, 1) $$

Where:
*   $\hat{y}^c_i$: Rendered color intensity for channel $c$ of image $i$ in linear space [S1].
*   $t_i$: Shutter speed (exposure time) of image $i$ [S1].
*   $\beta^c_{t_i}$: Learned scaling factor for channel $c$ and shutter speed $t_i$ [S1].
*   $1$: The upper bound for normalized linear RGB values [S1].

**Parameters:**
*   $\beta^c_{t_i}$: Initialized as a learnable parameter during optimization [S1]. Typical values depend on the sensor; for example, relative shifts between slow (1/1104s) and fast (1/181s) shutters can result in factors like (0.89, 0.93, 0.75) for Red, Green, and Blue respectively in the raw domain [S2].

**Edge Cases and Pitfalls:**
*   **Black Level:** The miscalibration is not caused by black level offsets [S2]. Shifting the black level higher or lower worsens the problem [S2]. Black level is an integer on the scale of 0 to 4095 for a 12-bit sensor [S2].
*   **Cause:** The exact cause is not fully understood but may involve sensor temperature changes, imprecise shutter timing, or low-level sensor characteristics [S2].
*   **Saturation:** Inputs should avoid saturated pixels during training, as the original data collection explicitly ensured no pixels were saturated to minimize noise effects [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shutter_miscalibration_correction(y_hat, t, beta):
    # y_hat: array of shape (H, W, 3) with linear RGB values
    # t: float, shutter speed (exposure time)
    # beta: dict mapping (channel_index, t) to scalar factor
    corrected = []
    for h in range(len(y_hat)):
        row = []
        for w in range(len(y_hat[h])):
            pixel = y_hat[h][w]
            corrected_pixel = []
            for c in range(3):
                b = beta[(c, t)]
                scaled = pixel[c] * t * b
                corrected_pixel.append(min(scaled, 1.0))
            row.append(corrected_pixel)
        corrected.append(row)
    return corrected
```

## Subtopics

### Radiometric Self-Calibration
The parent method optimizes radiometric parameters, specifically exposure and sensor bias, during reconstruction to correct for photometric errors [G]. It sets the foundation for per-image parameter optimization, whereas Shutter Miscalibration Correction specifically targets temporal exposure variations and per-channel scaling. Use it when optimizing global radiometric parameters is required before refining per-shutter corrections. [Radiometric Self-Calibration](1820-radiometric-self-calibration.md)

### Exposure Correction Strategy
A sibling method focusing on general exposure handling across training samples [G]. It differs from Shutter Miscalibration Correction by applying broader exposure adjustments rather than learned per-channel, shutter-speed-dependent scaling factors. Choose it when uniform exposure scaling suffices, but prefer Shutter Miscalibration Correction for raw data with channel-specific decay rates. [Exposure Correction Strategy](8760-exposure-correction-strategy.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Corrects significant color shifts (e.g., ~10-25% deviation) between slow and fast exposures that simple global scaling cannot fix [S2]. Enables training on datasets with highly variable exposure without manual pre-processing [S1].
*   **Limitations:** Requires raw or linear RGB data [S1]. Does not correct for black-level miscalibration, which must be handled separately or ignored as it exacerbates the issue [S2].
*   **When to use:** When training on datasets with varying shutter speeds (e.g., night scenes, HDR synthesis) and observing color channel drift [S1, S2].
*   **When not to use:** If all images have identical shutter speeds, or if the sensor is perfectly calibrated (rare in practice) [G].

## Background
The method was introduced in the context of "NeRF in the Dark" and "Lighting Every Darkness with 3DGS" to handle high dynamic range view synthesis from noisy raw images [S1, S2]. It addresses empirical observations from iPhone X sensors where shutter speed miscalibration causes non-uniform decay across color channels [S2]. The technique is part of a broader effort to make neural radiance fields robust to real-world sensor imperfections [S1, S2].

## Sources
[S1] Lighting Every Darkness with 3DGS: Fast Training and Real-Time Rendering for HDR View Synthesis, https://doi.org/10.52202/079017-2549, fetched 2026-10-26
[S2] NeRF in the Dark: High Dynamic Range View Synthesis from Noisy Raw Images, https://doi.org/10.1109/cvpr52688.2022.01571, fetched 2026-10-26
