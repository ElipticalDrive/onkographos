# Amplitude Distribution Estimation

Also called: Analysis Tools for Noise Quality, Noise Amplitude Distribution Estimation, Noise Quality Analysis Tools, Yoon et al. Noise Quality Metrics

## Overview
Amplitude Distribution Estimation evaluates the statistical quality of a procedural noise function by constructing a histogram of sampled noise values and comparing it to a reference Gaussian curve [S3]. The method plots a Gaussian function using either the expected variance (if known analytically) or the estimated variance from the samples as a reference [S2, S3]. It is used within optimization procedures to verify that noise generators produce values with the correct statistical spread [S2].

## How it works
**Inputs:**
- A procedural noise function $N(\mathbf{P})$ [G].
- A set of query points $\{\mathbf{P}_1, \dots, \mathbf{P}_M\}$ sampled from the domain [G].
- The expected variance $\sigma^2_{\text{expected}}$ (optional) [G].
- The number of histogram bins $B$ [G].

**Outputs:**
- A histogram $H$ of size $B$ storing frequency counts [G].
- A reference Gaussian curve $G(x)$ for visual comparison [S3].

**Data Structures:**
- **Histogram Array**: Array of size $B$ storing integer counts [G].
- **Sample Array**: Array of size $M$ storing scalar noise values $v_i = N(\mathbf{P}_i)$ [G].
- **Gaussian Parameters**: Scalars for mean $\mu$ and variance $\sigma^2$ [G].

**Steps:**
1. **Sampling**: Evaluate $N(\mathbf{P})$ at $M$ points to obtain values $v_i$ [G].
   $$ v_i = N(\mathbf{P}_i) \quad \text{for } i = 1 \dots M $$
2. **Variance Determination**: If $\sigma^2_{\text{expected}}$ is provided, use it; otherwise, compute the sample variance $\sigma^2_{\text{est}}$ [G].
   $$ \mu = \frac{1}{M} \sum_{i=1}^{M} v_i $$
   $$ \sigma^2_{\text{est}} = \frac{1}{M-1} \sum_{i=1}^{M} (v_i - \mu)^2 $$
   Let $\sigma^2 = \sigma^2_{\text{expected}}$ if known, else $\sigma^2_{\text{est}}$ [G].
3. **Histogram Construction**: Initialize $H$ of size $B$ with zeros [G]. Determine range $[v_{\min}, v_{\max}]$ from samples [G]. Map each $v_i$ to bin index $b_i$ and increment $H[b_i]$ [G].
   $$ b_i = \left\lfloor \frac{v_i - v_{\min}}{v_{\max} - v_{\min}} \times B \right\rfloor $$
   Clamp $b_i$ to $[0, B-1]$ [G].
4. **Reference Gaussian Calculation**: Define the Gaussian probability density function (PDF) using $\mu$ and $\sigma^2$ [S3].
   $$ G(x) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{(x-\mu)^2}{2\sigma^2}} $$
   Evaluate $G(x)$ at the center of each histogram bin to generate the reference curve [S3].
5. **Comparison**: Plot the normalized histogram (counts divided by $M \times \text{bin\_width}$) alongside $G(x)$ for visual quality assessment [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def estimate_amplitude_distribution(noise_func, points, num_bins, expected_variance=None):
    # Step 1: Sampling
    samples = [noise_func(p) for p in points]
    m = len(samples)
    if m == 0:
        return [], [], []

    # Step 2: Variance Estimation
    mean_val = sum(samples) / m
    if expected_variance is not None:
        variance = expected_variance
    else:
        variance = sum((v - mean_val) ** 2 for v in samples) / (m - 1)
    if variance == 0:
        variance = 1e-9

    # Step 3: Histogram Construction
    min_val = min(samples)
    max_val = max(samples)
    if min_val == max_val:
        histogram = [0] * num_bins
        histogram[0] = m
        gaussian_ref = [0] * num_bins
        gaussian_ref[0] = 1.0 / math.sqrt(2 * math.pi * variance)
        bin_centers = [min_val] * num_bins
        return histogram, gaussian_ref, bin_centers

    bin_width = (max_val - min_val) / num_bins
    histogram = [0] * num_bins
    for v in samples:
        bin_idx = int((v - min_val) / bin_width)
        if bin_idx >= num_bins:
            bin_idx = num_bins - 1
        histogram[bin_idx] += 1

    # Step 4: Reference Gaussian Calculation
    gaussian_ref = []
    bin_centers = []
    for i in range(num_bins):
        center = min_val + (i + 0.5) * bin_width
        bin_centers.append(center)
        exponent = -((center - mean_val) ** 2) / (2 * variance)
        pdf_val = (1.0 / math.sqrt(2 * math.pi * variance)) * math.exp(exponent)
        gaussian_ref.append(pdf_val)

    # Step 5: Normalization for plotting
    normalized_histogram = [count / (m * bin_width) for count in histogram]
    
    return normalized_histogram, gaussian_ref, bin_centers
```

**Parameters:**
- $M$ (Number of samples): Not given in the sources.
- $B$ (Number of bins): Not given in the sources.

**Edge Cases and Pitfalls:**
- **Zero Variance**: If the noise function is constant, $\sigma^2 = 0$ makes the Gaussian PDF undefined [G].
- **Boundary Bias**: Hard clamping or non-periodic boundaries can skew the distribution [G].
- **Anisotropy**: Some noise functions exhibit axis-aligned anisotropy, which may affect sample uniformity if the sampling grid aligns with the axes [G].

## Subtopics

### [Chi-Square Goodness-of-Fit Test for Noise](17149-chi-square-goodness-of-fit-test-for-noise.md)
A statistical method that quantifies the deviation between the observed histogram and the expected Gaussian distribution using the Chi-Square statistic. It sets itself apart from sibling methods by focusing exclusively on statistical amplitude fidelity rather than spatial frequency characteristics or periodicity. Choose it when verifying that noise generators match theoretical amplitude distributions during optimization.

### [Autocorrelation Periodicity Test](17150-autocorrelation-periodicity-test.md)
A method that analyzes the spatial correlation of noise samples to detect repeating patterns. It sets itself apart by focusing specifically on spatial recurrence rather than amplitude distribution or spectral bandwidth. Choose it when checking for unwanted periodic artifacts or lack of randomness in the spatial domain.

### [Band-Pass Test for Noise](17151-band-pass-test-for-noise.md)
A method that measures the spectral bandwidth of the noise by comparing the noise to a down-up-sampled version. It sets itself apart by evaluating spectral bandwidth rather than amplitude distribution or spatial recurrence. Choose it when optimizing for correct frequency content or wavelet-like properties.

### [Bartlett’s Method for Power Spectrum Estimation](17459-bartlett-s-method-for-power-spectrum-estimation.md)
A frequency-domain method that averages periodograms to estimate the power spectrum. It sets itself apart by operating in the frequency domain to characterize spectral energy distribution, unlike amplitude or spatial tests. Choose it when analyzing spectral energy variance reduction across multiple noise instances.

## Operating characteristics
- **Time Complexity**: $O(M)$, where $M$ is the number of samples [G].
- **Memory Complexity**: $O(B + M)$, where $B$ is the number of histogram bins and $M$ is the number of samples [G].
- **Strengths**: Simple to implement; provides immediate visual feedback on the statistical quality of the noise [G].
- **Limitations**: Does not detect spatial artifacts (periodicity, anisotropy) on its own; requires a large number of samples for accurate histogram estimation; sensitive to the choice of bin count [G].
- **When to use**: During the development and optimization of new noise functions to ensure they match the expected statistical properties [S2].
- **When not to use**: When spatial coherence or frequency content is the primary concern; use [Band-Pass Test](17151-band-pass-test-for-noise.md) or [Autocorrelation Test](17150-autocorrelation-periodicity-test.md) instead [G].

## Background
Amplitude distribution estimation is part of a suite of analysis tools presented by Yoon et al. [YLC04, YL08] for measuring the quality of procedural noise within optimization procedures [S2]. These tools include the Chi-Square goodness-of-fit test, autocorrelation periodicity detection, and band-pass tests [S1, S2]. The specific method of estimating amplitude distribution via histogram comparison with a Gaussian reference is described in surveys of procedural noise functions [S1, S2, S3]. It is used to verify that noise functions like Perlin noise, sparse convolution noise, and wavelet noise exhibit the expected statistical properties [S3].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27
[S3] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
