# Autocorrelation Periodicity Test
## Overview
The Autocorrelation Periodicity Test is a method to detect periodicity in procedural noise functions using autocorrelation [S1, S2]. It was introduced by Yoon et al. as one of several analysis tools for measuring noise quality within an optimization procedure [S1, S2]. It is distinguished from sibling methods like the Chi-Square Goodness-of-Fit Test and the Band-Pass Test by its specific focus on identifying periodic artifacts via autocorrelation rather than amplitude distribution or band-pass characteristics [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: A set of noise samples evaluated at spatial positions [G].
- Output: An autocorrelation profile or metric indicating the presence of periodicity [G].

**Data Structures:**
- Not given in the sources [S1, S2].

**Steps:**
1. Sample the noise function at a set of spatial positions [G].
2. Compute the autocorrelation of the sampled values across a range of displacement vectors [G].
3. Inspect the resulting autocorrelation profile to identify periodicity [G].

**Formulas:**
Not given in the sources [S1, S2]. A standard normalized autocorrelation formula is used [G]:
$$ R(\Delta) = \frac{\sum_{i=0}^{N-1-\Delta} x_i x_{i+\Delta}}{\sum_{i=0}^{N-1} x_i^2} $$
where $x_i$ is the zero-mean noise sample, $\Delta$ is the integer index offset corresponding to the spatial lag, $N$ is the number of samples, and the sum runs over all valid indices $i$ [G].

**Parameters:**
- Sampling resolution: Not given in the sources [S1, S2].
- Displacement/lag range: Not given in the sources [S1, S2].
- Periodicity threshold: Not given in the sources [S1, S2].

**Edge Cases and Pitfalls:**
- Boundary effects: Not given in the sources [S1, S2].
- Computational scaling: Not given in the sources [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def autocorrelation_periodicity_test(noise_samples, lags):
    """
    Compute normalized autocorrelation to detect periodicity in noise samples.
    Args:
        noise_samples: List of float values n(p_i).
        lags: List of integer offsets representing displacement vectors.
    Returns:
        correlation_values: List of normalized autocorrelation values for each lag.
    """
    n = len(noise_samples)
    if n == 0:
        return []
    # Step 1: Center the data (standard preprocessing for autocorrelation) [G]
    mean_val = sum(noise_samples) / n
    centered = [x - mean_val for x in noise_samples]
    # Step 2: Compute autocorrelation for each lag [G]
    correlation_values = []
    variance = sum(x * x for x in centered)
    if variance == 0:
        return [0.0] * len(lags)
    for lag in lags:
        if lag == 0:
            correlation_values.append(1.0)
            continue
        sum_products = 0.0
        for i in range(n - lag):
            sum_products += centered[i] * centered[i + lag]
        correlation_values.append(sum_products / variance)
    return correlation_values
```

## Subtopics

### [Chi-Square Goodness-of-Fit Test for Noise](17149-chi-square-goodness-of-fit-test-for-noise.md)
Evaluates amplitude distribution quality. Choose when checking for Gaussianity.

### [Band-Pass Test for Noise](17151-band-pass-test-for-noise.md)
Measures spectral bandwidth using down-up-sampling differences. Choose when assessing frequency content.

### [Bartlett’s Method for Power Spectrum Estimation](17459-bartlett-s-method-for-power-spectrum-estimation.md)
Estimates power spectrum via averaged periodograms. Choose when analyzing frequency domain characteristics.

## Operating characteristics
- Time and memory complexity: Not given in the sources [S1, S2].
- Measured performance: Not given in the sources [S1, S2].
- Scaling: Not given in the sources [S1, S2].
- Strengths: Directly detects periodicity in noise using autocorrelation [S1, S2].
- Limitations: Requires sampling the noise field to compute correlations [G].
- When to use: When measuring noise quality during optimization procedures [S1, S2].
- When not to use: When the goal is to analyze amplitude distribution or band-pass characteristics instead [S1, S2].

## Background
The Autocorrelation Periodicity Test was presented by Yoon et al. [YLC04, YL08] as part of a suite of analysis tools for measuring the quality of procedural noise within an optimization procedure [S1, S2]. It is cited in surveys of procedural noise functions as a method for detecting periodicity [S1, S2].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
