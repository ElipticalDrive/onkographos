# Double Phase Coding
## Overview
Double phase coding is a technique to encode a complex optical field with arbitrary amplitude and phase onto a phase-only Spatial Light Modulator (SLM) by decomposing it into the sum of two phase-only fields [S1]. It sets itself apart from standard phase-only encoding (which discards amplitude information) and off-axis holography (which requires spatial filtering of diffraction orders) by utilizing the interference of two interleaved phase patterns to reconstruct the target complex field [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A target complex field $c(x)$ defined on the SLM plane, where $x$ is the spatial coordinate [S1]. This field is represented by its amplitude $a(x)$ and phase $\phi(x)$, such that $c(x) = a(x)e^{i\phi(x)}$ [S1].
*   **Output:** A single phase-only hologram pattern $H(x)$ suitable for display on a phase-only SLM [S1].

**Data Structures:**
*   The input field is represented as two arrays of floating-point numbers: $A$ (amplitude) and $\Phi$ (phase), both of size $W \times H$ (SLM resolution) [S1].
*   The output hologram is a single array $H$ of size $W \times H$, containing phase values in radians [S1].

**Formulas:**
The core principle is that a complex field can be represented as the average of two phase-only vectors:
$$ c(x) = a(x)e^{i\phi(x)} = 0.5 \left( e^{i\phi_1(x)} + e^{i\phi_2(x)} \right) $$
where the two phase components are defined as:
$$ \phi_1(x) = \phi(x) - \cos^{-1}(a(x)) $$
$$ \phi_2(x) = \phi(x) + \cos^{-1}(a(x)) $$

**Parameters:**
*   **SLM Phase Range:** The SLM must support a phase modulation range of at least $3\pi$ [S1]. This is because $\phi_1(x)$ and $\phi_2(x)$ span a $3\pi$ range [S1]. While not a strict theoretical requirement for the math, it is necessary to mitigate aberrations caused by phase wrapping in current hardware [S1].

**Steps:**
1.  **Calculate Phase Components:** For each pixel $x$, compute $\phi_1(x)$ and $\phi_2(x)$ using the formulas above [S1]. Note that $\cos^{-1}(a(x))$ is real-valued for $0 \le a(x) \le 1$ [G].
2.  **Recenter Phases:** Mitigate nonuniform quantization by recentering phases such that the majority of phases lie within the $0–2\pi$ range [S1]. This involves shifting $\phi_1$ and $\phi_2$ by integer multiples of $2\pi$ to minimize the number of values falling into the $2\pi–3\pi$ range [S1].
3.  **Interleave:** Interleave $\phi_1(x)$ and $\phi_2(x)$ into a single checkerboard pattern $H(x)$ [S1]. This step assumes $\phi(x)$ is sufficiently smooth [S1]. If using the Fresnel method, smoothness is achieved by normalizing the phase at the center of the Fresnel fringe pattern to zero [S1]. For light fields, the distance from the camera plane to the pixel is used to determine the initial phase [S1].
    *   If $x$ is an even pixel (e.g., even row, even column), $H(x) = \phi_1(x)$ [S1].
    *   If $x$ is an odd pixel (e.g., odd row, odd column), $H(x) = \phi_2(x)$ [S1].
    *   The specific interleaving pattern (checkerboard) creates a high-frequency carrier [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def double_phase_coding(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """
    Encodes a complex field into a phase-only hologram using double phase coding.
    
    Args:
        amplitude: 2D array of shape (H, W) with values in [0, 1].
        phase: 2D array of shape (H, W) with values in radians.
        
    Returns:
        hologram: 2D array of shape (H, W) with phase values in radians.
    """
    # Step 1: Calculate the two phase components
    # acos is defined for amplitude in [0, 1] [G]
    acos_amp = np.arccos(amplitude)
    
    phi1 = phase - acos_amp
    phi2 = phase + acos_amp
    
    # Step 2: Recenter phases to mitigate nonuniform quantization
    # Shift phases by multiples of 2*pi so the majority lie within [0, 2*pi] [S1]
    phi1 = np.mod(phi1, 2 * np.pi)
    phi2 = np.mod(phi2, 2 * np.pi)
    
    # Step 3: Interleave into a checkerboard pattern [S1]
    H = np.zeros_like(phi1)
    
    # Create masks for even/odd pixel positions
    rows, cols = phi1.shape
    y, x = np.ogrid[:rows, :cols]
    
    # Checkerboard: (x + y) % 2 == 0 for one phase, 1 for the other [S1]
    mask_even = (x + y) % 2 == 0
    mask_odd = ~mask_even
    
    H[mask_even] = phi1[mask_even]
    H[mask_odd] = phi2[mask_odd]
    
    return H
```

**Edge Cases and Pitfalls:**
*   **Ghost Images:** Ghost images caused by the high frequency checkerboard pattern of the coding pattern itself are an artifact of double phase coding [S1]. These ghost images are formed closer than the typical higher diffraction orders, making them harder to filter out without also losing angular information in the hologram itself for view-dependent effects and depth of field [S1].
*   **Nonuniform Quantization:** Nonuniform quantization of phase levels degrades image quality; specifically, quantization is much finer in the $0–2\pi$ range than in the $2\pi–3\pi$ range required for double phase coding [S1].
*   **Phase Wrap Artifacts:** If the SLM does not support $>2\pi$ phase modulation, phase wrap artifacts occur [S1].
*   **Smoothness Requirement:** Interleaving assumes the phase $\phi(x)$ is sufficiently smooth [S1].

## Subtopics

### [Per-pixel SLM calibration via double-phase encoding](24400-per-pixel-slm-calibration-via-double-phase-encoding.md)
Generates a per-pixel LUT for phase-only SLMs to correct non-linear voltage-to-phase responses and spatial non-uniformity, specifically for holograms using Double Phase Coding. It ensures accurate $\pi$ phase offsets required for deep black in checkerboard gratings.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels, as it involves per-pixel arithmetic and interleaving [G].
*   **Memory Complexity:** $O(N)$ for storing the input amplitude, phase, and output hologram [G].
*   **Strengths:** Allows full complex field encoding on phase-only SLMs without the need for spatial filtering of diffraction orders (unlike off-axis holography) [S1].
*   **Limitations:** Introduces ghost images due to the checkerboard pattern [S1]. Requires SLMs with extended phase range ($>2\pi$) to avoid wrap artifacts [S1]. Image quality is sensitive to nonuniform quantization of phase levels [S1].
*   **When to use:** When full complex field modulation is required on a phase-only SLM and the SLM supports an extended phase range [S1].
*   **When not to use:** When the SLM is limited to $0–2\pi$ phase range, or when ghost images cannot be tolerated or filtered out [S1].

## Background
The double phase coding algorithm is well known, with origins traced to Hsueh and Sawchuk (1978) [S1]. It was recently employed by Maimone et al. (2017) in the context of holographic near-eye displays based on overlap-add stereograms [S1].

## Sources
[S1] Holographic near-eye displays based on overlap-add stereograms, https://doi.org/10.1145/3355089.3356517, fetched 2026-11-01
