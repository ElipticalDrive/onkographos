# Spectral Multiple Importance Sampling

Also called: Chromatic Media Sampling with MIS, Single-sample MIS for Spectra, Spectral Multiple Importance Sampling (MIS) for Wavelengths, Spectral Volume Sampling

## Overview
Spectral Multiple Importance Sampling is a technique for handling spectrally varying participating media in volumetric path tracing by applying the single-sample MIS estimator to wavelength selection [S2]. It solves the problem where a single sampling probability density function derived from one wavelength yields high variance or invalid estimates when evaluated at other wavelengths [S2]. It differs from standard monochromatic approaches by balancing contributions across spectral channels using an empirical discrete distribution, and from full spectral integration by sampling a single channel while weighting the result [S1, unofficial][S2].

## How it works
**Inputs:**
*   Current path throughput vector $T$ (spectral or RGB) [S1, unofficial].
*   Medium single scattering albedo vector $\alpha$ (spectral or RGB) [S1, unofficial].
*   Number of spectral samples $n$ [S2].
*   Random number generator state [S1, unofficial].

**Outputs:**
*   Selected wavelength index $k \in \{0, \dots, n-1\}$ [S1, unofficial].
*   MIS weights $w_{\lambda_i}$ for all $i \in \{0, \dots, n-1\}$ [S2].

**Data Structures:**
*   `throughput_albedo`: A vector of size $n$ containing the product $T_i \cdot \alpha_i$ for each channel $i$ [S1, unofficial].
*   `DiscreteEmpiricalDistribution1D`: A discrete distribution object constructed from the `throughput_albedo` vector [S1, unofficial].
*   `pmf`: An array of size $n$ storing the probability mass function values for each channel [S1, unofficial].

**Steps:**
1.  Compute the product of the current path throughput and the medium's single scattering albedo for each wavelength channel:
    $$ \text{throughput\_albedo}_i = T_i \cdot \alpha_i $$
2.  Construct a discrete empirical distribution from the `throughput_albedo` vector [S1, unofficial].
3.  Sample a channel index $k$ from this distribution using the random number generator:
    $$ k = \text{DiscreteEmpiricalDistribution1D}.sample() $$
4.  Evaluate the probability mass $p_{\lambda_i}$ for each wavelength $i$ under the sampling strategy [S2]. The source PDF $p_{\lambda_i}$ is the probability of selecting wavelength $i$ from the empirical distribution [S1, unofficial].
5.  Calculate the MIS weight for the sampled wavelength $\lambda_k$ and all other wavelengths $\lambda_i$ using the balance heuristic [S2]. The weight $w_{\lambda_i}(x)$ for any wavelength $i$ is:
    $$ w_{\lambda_i}(x) = \frac{p_{\lambda_i}(x)}{\sum_{j=1}^{n} p_{\lambda_j}(x)} $$
    The balance heuristic is optimal for single-sample MIS [S2]. The discrete probability of sampling using a specific wavelength $\lambda_1$ is uniform at $q = 1/n$ [S2].
6.  Return the selected index $k$ and the computed weights [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def spectral_mis_sample(throughput, albedo, n):
    """
    Samples a wavelength channel using Spectral MIS.
    Args:
        throughput: List of n floats, current path throughput per channel.
        albedo: List of n floats, medium single scattering albedo per channel.
        n: Number of spectral samples.
    Returns:
        k: Selected channel index.
        weights: List of n floats, MIS weights for each channel.
    """
    # Step 1: Compute throughput * albedo
    throughput_albedo = [t * a for t, a in zip(throughput, albedo)]

    # Step 2: Create discrete distribution and normalize
    total = sum(throughput_albedo)
    if total == 0.0:
        probs = [1.0 / n] * n
    else:
        probs = [ta / total for ta in throughput_albedo]

    # Step 3: Sample channel index k using cumulative distribution
    u = random.random()  # Draws uniform random number in [0, 1) [G]
    cumulative = 0.0
    k = n - 1
    for i in range(n):
        cumulative += probs[i]
        if u < cumulative:
            k = i
            break

    # Step 4 & 5: Calculate MIS weights using balance heuristic
    # Formula: w_lambda_i(x) = p_lambda_i(x) / sum(p_lambda_j(x)) [S2]
    denominator = sum(probs)
    weights = [p / denominator for p in probs]

    return k, weights
```

**Parameters:**
*   $n$: Number of spectral samples [S2]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Zero Throughput/Albedo:** If all `throughput_albedo` values are zero, the distribution is undefined. A uniform distribution is used as a fallback [G].
*   **Precision:** Floating-point round-off errors in the calculation of `throughput_albedo` or probabilities should be clamped to zero to avoid negative probabilities [S2].
*   **Variance:** If the medium's extinction coefficients vary significantly between wavelengths, using a single sampling PDF can lead to infinite variance for unsampled wavelengths if the sampled PDF is zero where the target PDF is non-zero [S2, S3]. Spectral MIS reduces variance by weighting contributions, but does not eliminate the risk if the sampling distribution is a poor match for some wavelengths [S2, S3].

## Subtopics

### [Chromatic Null-Scattering Free-Flight Sampling](6634-chromatic-null-scattering-free-flight-sampling.md)
This method extends null-scattering free-flight sampling to handle spectrally varying media by sampling a single color channel (R, G, or B) for distance determination while averaging the PDFs across all channels to maintain unbiasedness. It solves the problem where a single sampling PDF based on one wavelength is a poor match or invalid for other wavelengths, causing high variance in spectral path tracing. It differs from standard monochromatic null-scattering by introducing channel selection logic and PDF averaging, and from full spectral sampling by reducing the per-step computational cost to a single channel's majorant evaluation.

### [Wavelength Sampling via Balance Heuristic MIS](19697-wavelength-sampling-via-balance-heuristic-mis.md)
This method samples a single color channel (wavelength) for volumetric path tracing steps proportional to the product of the ray's spectral throughput and the medium's single scattering albedo. It addresses the variance caused by spectrally varying medium properties, where a single sampling PDF based on one wavelength may be a poor match or invalid for others. It sets itself apart from Spectral Multiple Importance Sampling by reducing the problem to a discrete categorical selection of channels rather than continuous spectral integration, and from Chromatic Null-Scattering Free-Flight Sampling by using a balance heuristic on the albedo/throughput product rather than null-scattering coefficients [G].

### Scalar Extinction Constraint
A technique to avoid infinite variance when sampling transport equations for multiple wavelengths simultaneously by limiting the extinction coefficient to a single scalar value shared across all wavelengths [S3]. It enforces the constraint that for every pair of wavelengths $\lambda_1, \lambda_2$, the total extinction coefficients are equal: $\sigma_{a,\lambda_1}(x) + \sigma_{s,\lambda_1}(x) = \sigma_{a,\lambda_2}(x) + \sigma_{s,\lambda_2}(x) = \sigma_t(x)$ [S3]. If this constraint is not met, specifically if $\sigma_{t,\lambda_2} \geq 2\sigma_{t,\lambda_1}$, the variance on wavelength $\lambda_1$ can be arbitrarily high or infinite [S3]. This approach is suitable when extinction depends only on particle density/size (color varies via BSDF-like probabilities), but for atmospheric scattering, solving transport equations separately for each wavelength is preferred [S3].

## Operating characteristics
*   **Time Complexity:** $O(n)$ per step, where $n$ is the number of spectral samples [G].
*   **Memory Complexity:** $O(n)$ to store the `throughput_albedo` vector and weights [G].
*   **Strengths:** Unbiased, handles spectrally varying media effectively, reduces variance compared to single-wavelength sampling [S2].
*   **Limitations:** Does not eliminate variance entirely if the sampling distribution is a poor match for some wavelengths [S2]. Requires maintaining spectral throughput and albedo vectors [S1, unofficial].
*   **When to use:** When rendering spectrally varying participating media and variance from single-wavelength sampling is unacceptable [S2].
*   **When not to use:** When computational resources are extremely limited and monochromatic rendering is sufficient, or when the medium's spectral properties are uniform [G].

## Background
Spectral Multiple Importance Sampling originates from the need to handle spectrally varying participating media in Monte Carlo light transport algorithms [S2]. The problem of variance in spectral path tracing was identified in early work on unbiased global illumination with participating media [S3]. The application of MIS to wavelength selection, specifically using the single-sample estimator and balance heuristic, was detailed in the context of volume scattering integrators [S2]. The technique is implemented in various volumetric path tracers to ensure unbiased spectral rendering [S1, unofficial].

## Sources
[S1] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S2] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
[S3] Unbiased Global Illumination with Participating Media, http://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/ugiwpm.pdf, fetched 2026-10-30
