# Speckle Correlation Acquisition for Phase Functions
Also called: Direct Phase Function Acquisition via Speckle Correlation, Direct acquisition, Direct acquisition of volumetric scattering phase function using speckle correlations, Direct material acquisition using speckle correlations, Empirical Speckle Correlation Acquisition, Phase function from speckles, Speckle Correlation Phase Function Measurement

## Overview
This method extracts the volumetric scattering phase function $\rho$ directly from measured speckle correlations, avoiding the need for computationally demanding inverse rendering optimization [S1]. It solves the problem of measuring phase functions in thick media by capturing speckle images under two different illumination directions and computing their spatial correlation to isolate single-scattering light paths [S1]. Unlike naive intensity profiling which assumes thin samples, this method isolates single scattering by using non-zero displacement, allowing accurate phase function estimation even in thick samples (Optical Depth up to 7-8) [S1].

## How it works
**Inputs:**
- Two speckle images $I_{\hat{i}_1}(\hat{v})$ and $I_{\hat{i}_2}(\hat{v})$ captured under two different illumination directions $\hat{i}_1$ and $\hat{i}_2$ [S1].
- The displacement vector $\mathbf{\Delta} = \hat{i}_2 - \hat{i}_1$ between the illumination directions [S1].
- A local window size $W$ for spatial averaging [S1].

**Outputs:**
- The estimated correlation $C(\boldsymbol{\tau})$ at scattering angle $\boldsymbol{\tau}$, which is proportional to the phase function $\rho(|\boldsymbol{\tau}|)$ [S1].

**Data Structures:**
- **Image:** 2D array of pixel intensities.
- **Window:** A square sub-region of the image of size $w \times w$ pixels.
- **Shift:** A 2D integer vector $(\Delta_x, \Delta_y)$ representing the pixel displacement required to align speckle features [S1].

**Parameters:**
- **Wavelength:** 632nm (He-Ne laser) [S1].
- **Focal Length:** 10.5cm [S1].
- **Beam Diameter:** 3mm [S1].
- **Window Size:** 100x100 pixels is typical; speckle grain size is ~2 pixels [S1].
- **Sample Thickness:** 250μm (using spacing stickers) or ~40μm (tape layers) [S1].

**Steps:**

1.  **Setup Optical System:** Construct a 4f system [S1]. Place two lenses of focal length $f$ separated by distance $2f$ [S1]. Place the scattering sample halfway between them [S1]. Place a coherent point source (laser) at the focal plane of the first lens and a 2D sensor at the focal plane of the second lens [S1].
2.  **Sample Preparation:** Cast the target material between two microscope glass slides using spacing stickers to ensure parallelism and uniform thickness [S1].
3.  **Capture Images:**
    a. Translate the point source laterally on a 2D stage to tilt the illumination beam, creating direction $\hat{i}_1$ [S1]. Capture image $I_{\hat{i}_1}$.
    b. Translate the source to create direction $\hat{i}_2$ [S1]. Capture image $I_{\hat{i}_2}$.
    c. Repeat for multiple sample locations to average empirical speckle products [S1].
4.  **Filter Bad Images:** Reject images where the maximal energy of the ballistic term is too far from the median [S1].
5.  **Register Images:**
    a. Detect the strongest pixel in each image to find the center of the ballistic term [S1].
    b. Compute global shift $\mathbf{\Delta}$.
    c. Globally shift $I_{\hat{i}_2}$ by $\mathbf{\Delta}$ [S1].
    d. For every local window, apply a small local shift to maximize correlation, accounting for optical distortions [S1].
6.  **Compute Correlation:** For a target scattering angle $\boldsymbol{\tau}$, compute the correlation $C(\boldsymbol{\tau})$ using spatial averaging over a local window $W$ around $\boldsymbol{\tau}$:
    $$ C(\boldsymbol{\tau}) = \frac{1}{N} \sum_{\boldsymbol{\zeta} \in W} \left[ I_1(\hat{i}_1 + \boldsymbol{\tau} + \boldsymbol{\zeta}) \cdot I_2(\hat{i}_1 + \boldsymbol{\tau} + \boldsymbol{\zeta} + \mathbf{\Delta}) \right] - \left( \frac{1}{N} \sum_{\boldsymbol{\zeta} \in W} I_1(\hat{i}_1 + \boldsymbol{\tau} + \boldsymbol{\zeta}) \right) \left( \frac{1}{N} \sum_{\boldsymbol{\zeta} \in W} I_2(\hat{i}_1 + \boldsymbol{\tau} + \boldsymbol{\zeta} + \mathbf{\Delta}) \right) $$
    where $N$ is the number of pixels in window $W$ [S1].
7.  **Optimize Measurement Direction:** For rotationally invariant phase functions, select measurement directions $\boldsymbol{\tau}$ such that $\mathbf{\Delta} \cdot \boldsymbol{\tau} = 0$ to maximize correlation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_phase_function(image1, image2, delta, window_size=100):
    """
    Computes the phase function from two speckle images.
    
    Args:
        image1: 2D list of floats, speckle image under illumination i1.
        image2: 2D list of floats, speckle image under illumination i2.
        delta: tuple (dx, dy), global shift to align speckles.
        window_size: int, size of the local window for correlation.
        
    Returns:
        correlation_map: 2D list of floats, estimated correlation C(tau).
    """
    h = len(image1)
    w = len(image1[0])
    half_w = window_size // 2
    
    # Initialize correlation map
    correlation_map = [[0.0 for _ in range(w)] for _ in range(h)]
    
    # Step 1: Global Shift
    # Shift image2 by delta to align speckle features.
    # We pad image2 to handle boundaries safely.
    pad_y = abs(delta[1])
    pad_x = abs(delta[0])
    padded_image2 = [[0.0 for _ in range(w + 2 * pad_x)] for _ in range(h + 2 * pad_y)]
    for r in range(h):
        for c in range(w):
            padded_image2[r + pad_y][c + pad_x] = image2[r][c]
            
    # Apply shift
    shifted_image2 = [[0.0 for _ in range(w)] for _ in range(h)]
    dy, dx = delta
    for r in range(h):
        for c in range(w):
            src_r = r + dy
            src_c = c + dx
            if 0 <= src_r < h + 2 * pad_y and 0 <= src_c < w + 2 * pad_x:
                shifted_image2[r][c] = padded_image2[src_r][src_c]
            else:
                shifted_image2[r][c] = 0.0
                
    # Step 2: Local Correlation Estimation
    for y in range(half_w, h - half_w):
        for x in range(half_w, w - half_w):
            # Define local window W around position (x, y)
            y_start = y - half_w
            y_end = y + half_w
            x_start = x - half_w
            x_end = x + half_w
            
            # Extract windows
            window1 = [row[x_start:x_end] for row in image1[y_start:y_end]]
            window2 = [row[x_start:x_end] for row in shifted_image2[y_start:y_end]]
            
            # Number of pixels in window
            N = window_size * window_size
            
            # Compute mean intensities
            sum1 = sum(sum(row) for row in window1)
            sum2 = sum(sum(row) for row in window2)
            mean1 = sum1 / N
            mean2 = sum2 / N
            
            # Compute covariance: C(tau) = E[I1 * I2] - E[I1] * E[I2]
            product_sum = sum(pixel1 * pixel2 for row1, row2 in zip(window1, window2) for pixel1, pixel2 in zip(row1, row2))
            product_mean = product_sum / N
            
            correlation_map[y][x] = product_mean - mean1 * mean2
            
    # Note: Sources mention applying local shifts per window to maximize correlation for distortion correction, 
    # but do not provide an algorithm for this step.
            
    return correlation_map
```

**Edge Cases and Pitfalls:**
- **Ballistic Light Saturation:** Ballistic light focuses on a small number of pixels, causing high saturation that corrupts scattered values, preventing measurement of small $\tau$ values (small angles) [S1].
- **Angular Range Limit:** The lens aperture limits the maximal measurable scattering angle to about 8 degrees [S1].
- **High OD Noise:** For very thick samples (e.g., OD=11.1), the correlation is too noisy for practical usage [S1].
- **Window Size:** Smaller windows are noisy; very large windows over-smooth the phase function [S1].

## Subtopics

### [Signal-to-Noise Ratio (SNR) Analysis for Covariance Estimation](21065-signal-to-noise-ratio-snr-analysis-for-covariance-estimation.md)
This method quantifies the statistical reliability of estimating the covariance between two complex speckle fields from empirical image data, which is the core operation in [Speckle Correlation Acquisition for Phase Functions](18309-speckle-correlation-acquisition-for-phase-functions.md). It derives the expected Signal-to-Noise Ratio (SNR) for the estimator $X$ of the cross-covariance term $|C_{12}|^2$. It sets apart from naive intensity profiling by providing a theoretical bound on noise based on speckle statistics, guiding the selection of window sizes and the number of averaged frames to balance noise reduction against spatial blurring.

### [Non-parametric scattering phase function acquisition from single image](24367-non-parametric-scattering-phase-function-acquisition-from-si.md)
This method acquires the non-parametric scattering phase function $p(u)$ of a real participating medium from a single captured image of scattered light. It solves the problem of measuring phase functions without requiring ground-truth single-scattering references or complex goniometric setups, by exploiting the mathematical relationship that the radial derivative of the circularly integrated flux is proportional to the phase function. It differs from [Speckle Correlation Acquisition for Phase Functions](18309-speckle-correlation-acquisition-for-phase-functions.md) by relying on direct flux integration and differentiation rather than speckle correlation statistics, and from [Signal-to-Noise Ratio (SNR) Analysis for Covariance Estimation](21065-signal-to-noise-ratio-snr-analysis-for-covariance-estimation.md) by focusing on deterministic geometric optics derivation rather than statistical noise modeling [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Validated on materials like silica beads, polystyrene, lotion, honey, wax, toothpaste, milk, mustard, conditioner, and clay [S1].
- **Scaling:** SNR improves when the number of averaged pixels $N$ increases [S1].
- **Strengths:** Extracts phase function directly from measurements even in medium-thickness volumes, avoiding inverse rendering optimization [S1]. Yields higher anisotropy parameters (g) than naive intensity estimates (e.g., Lotion: 0.90 vs 0.85) [S1].
- **Limitations:** Limited angular range (up to 8 degrees) due to lens aperture. Ballistic light saturation corrupts small angle measurements. High OD samples produce noisy correlations [S1].

## Background
This method was introduced by Marina Alterman, Evgeniia Saiko, and Anat Levin in the paper "Direct acquisition of volumetric scattering phase function using speckle correlations" published in the SA '22 Conference Papers (December 6–9, 2022, Daegu, Republic of Korea) [S1]. It builds on the principle that speckle correlations serve as a gating mechanism to isolate single-scattering light paths, which are proportional to the phase function [S1].

## Sources
[S1] Direct acquisition of volumetric scattering phase function using speckle correlations, https://zenodo.org/records/7660182, fetched 2026-10-26
