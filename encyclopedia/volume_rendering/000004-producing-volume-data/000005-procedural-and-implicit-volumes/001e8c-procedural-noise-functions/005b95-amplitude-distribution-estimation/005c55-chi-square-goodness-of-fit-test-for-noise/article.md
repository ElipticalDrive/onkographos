# Chi-Square Goodness-of-Fit Test for Noise

Also called: Chi-Square Goodness-of-Fit Test for Noise Quality, Chi-Square Noise Quality Metric

## Overview
The Chi-Square Goodness-of-Fit Test for Noise measures the quality of the amplitude distribution of a procedural noise function [S1, S2]. It compares a histogram of sampled noise values against an expected theoretical distribution, typically Gaussian [S1]. It is distinguished from sibling methods like the Autocorrelation Periodicity Test and Band-Pass Test by focusing exclusively on statistical amplitude fidelity rather than spatial frequency characteristics or periodicity [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ noise samples $\{x_1, \dots, x_N\}$ from the function [G].
*   **Input:** Target distribution parameters $\mu$ (mean) and $\sigma^2$ (variance) [S1].
*   **Output:** Chi-square statistic $\chi^2$ quantifying deviation from the expected distribution [G].

**Data Structures:**
*   **Histogram:** $B$ equal-width bins spanning the theoretical range [G].
*   **Observed Counts:** Array $O_i$ for $i=1 \dots B$, counting samples in each bin [G].
*   **Expected Counts:** Array $E_i$ for $i=1 \dots B$, representing expected samples per bin under the target distribution [G].

**Steps:**
1.  **Sample:** Acquire $N$ values from the noise function [G].
2.  **Define Bins:** Partition the theoretical range into $B$ equal-width bins [G].
3.  **Compute Observed Counts:** Assign each sample to its bin and increment $O_i$ [G].
4.  **Compute Expected Counts:** Calculate bin probabilities $p_i$ from the target cumulative distribution function (CDF) [G]. Set $E_i = N \cdot p_i$ [G]. Use known $\sigma^2$ directly, or estimate it from the samples if unknown [S1].
5.  **Calculate Statistic:** Compute the chi-square statistic:
    $$ \chi^2 = \sum_{i=1}^{B} \frac{(O_i - E_i)^2}{E_i} $$
    [G].
6.  **Interpret:** Lower $\chi^2$ indicates better distribution fidelity [G]. Degrees of freedom are $B - 1 - k$, where $k$ is estimated parameters [G].

**Parameters:**
*   **Number of Bins ($B$):** Not given in the sources. [G]
*   **Target Distribution:** Typically Gaussian [S1].

**Edge Cases and Pitfalls:**
*   **Empty Bins:** If $E_i = 0$, the term is undefined. [G] Merge bins with low expected counts [G].
*   **Sample Size:** $N$ must be sufficiently large for the chi-square approximation to hold [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def chi_square_noise_quality(samples, num_bins, target_mean, target_variance):
    n = len(samples)
    if n == 0:
        return 0.0
    std = math.sqrt(target_variance)
    # Use theoretical range to match expected distribution [G]
    lower_bound = target_mean - 4 * std
    upper_bound = target_mean + 4 * std
    bin_width = (upper_bound - lower_bound) / num_bins
    observed = [0] * num_bins
    for x in samples:
        idx = int((x - lower_bound) / bin_width)
        if idx >= num_bins: idx = num_bins - 1
        if idx < 0: idx = 0
        observed[idx] += 1
    expected = [0.0] * num_bins
    for i in range(num_bins):
        x1 = lower_bound + i * bin_width
        x2 = x1 + bin_width
        # Gaussian CDF using erf [G]
        p1 = 0.5 * (1 + math.erf((x1 - target_mean) / (std * math.sqrt(2))))
        p2 = 0.5 * (1 + math.erf((x2 - target_mean) / (std * math.sqrt(2))))
        expected[i] = n * (p2 - p1)
    chi2 = 0.0
    for i in range(num_bins):
        if expected[i] > 0:
            chi2 += ((observed[i] - expected[i]) ** 2) / expected[i]
    return chi2
```

## Subtopics

### Autocorrelation Periodicity Test
Detects periodicity in noise using autocorrelation. It sets itself apart by evaluating spatial repetition rather than amplitude statistics. Choose it when spatial periodicity is a concern. [Autocorrelation Periodicity Test](17150-autocorrelation-periodicity-test.md)

### Band-Pass Test for Noise
Measures band-pass characteristics using down-up-sampled differences. It sets itself apart by quantifying frequency bandwidth rather than amplitude distribution. Choose it when frequency bandwidth is critical. [Band-Pass Test for Noise](17151-band-pass-test-for-noise.md)

### Bartlett’s Method for Power Spectrum Estimation
Estimates power spectrum by averaging periodograms. It sets itself apart by providing spectral density analysis rather than amplitude or spatial checks. Choose it when spectral density analysis is required. [Bartlett’s Method for Power Spectrum Estimation](17459-bartlett-s-method-for-power-spectrum-estimation.md)

## Operating characteristics
*   **Time Complexity:** $O(N + B)$ [G].
*   **Memory Complexity:** $O(B)$ for histogram storage [G].
*   **Strengths:** Provides a quantitative metric for amplitude distribution fidelity [S1, S2].
*   **Limitations:** Only evaluates amplitude distribution; spatial and frequency properties require separate tests [S1, S2]. Sensitive to bin count and sample size [G].
*   **When to Use:** When optimizing noise functions for statistical correctness of amplitude values [S1, S2].
*   **When Not to Use:** When spatial properties (periodicity, band-pass) are the primary concern [S1, S2].

## Background
The method was presented by Yoon et al. in [YLC04] and [YL08] as part of a suite of analysis tools for measuring noise quality within optimization procedures [S1, S2]. It is cited in procedural noise surveys as a standard technique for evaluating amplitude distribution quality [S1, S2].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
