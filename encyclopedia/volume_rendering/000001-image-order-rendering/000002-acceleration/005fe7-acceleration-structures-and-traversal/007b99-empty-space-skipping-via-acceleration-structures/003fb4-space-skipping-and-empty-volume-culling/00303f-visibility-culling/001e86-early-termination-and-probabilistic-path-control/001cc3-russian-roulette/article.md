# Russian Roulette

Also called: Monte Carlo termination, Probabilistic Path Termination, RR termination, Russian Roulette Termination, Russian Roulette for Ray Marching Termination, Russian Roulette for Ray Termination, Russian Roulette for Volumetric Paths

## Overview
Russian Roulette is a randomized early-out technique used in volume rendering to remove the statistical bias introduced by deterministic early termination thresholds [S1, unofficial][S2, unofficial][S3, unofficial]. While deterministic cutoffs discard the remaining ray contribution when transmittance drops below a threshold, Russian Roulette probabilistically terminates the ray and scales the contribution of surviving paths to maintain an unbiased expectation [S1, unofficial][S4, unofficial]. This optimization avoids unnecessary computations for negligible contributions, at the cost of adding noise to the image [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current accumulated transmittance $T$ (or throughput weight $W$), termination probability parameter $p_{rr}$ (or compensation factor $D$), and a uniform random number generator [S1, unofficial][S4, unofficial][S5, unofficial].
*   **Output:** Boolean indicating whether the ray is terminated, and updated transmittance or weight if continued [G].

**Data Structures:**
*   Standard floating-point variables for transmittance $T$ (scalar or RGB spectrum) and random number $r \in [0, 1]$ [G].

**Numbered Steps:**
1.  **Check Threshold:** If the current accumulated transmittance $T$ (or weight $W$) is greater than or equal to the threshold $T_{thresh}$, continue marching normally [S5, unofficial].
2.  **Generate Random Number:** Sample a uniform random number $r$ from $[0, 1]$ [S1, unofficial][S4, unofficial].
3.  **Decision:** 
    *   If using a fixed compensation factor $D$: If $r > 1/D$, terminate the ray [S1, unofficial][S5, unofficial].
    *   If using a continuation probability $p_{rr}$: If $r \ge p_{rr}$, terminate the ray [S4, unofficial].
4.  **Compensation (if continued):** 
    *   If using $D$: Multiply the current transmittance $T$ by $D$ [S1, unofficial][S5, unofficial].
    *   If using $p_{rr}$: Divide the current weight $W$ (or transmittance $T$) by $p_{rr}$ [S4, unofficial].
5.  **Termination (if terminated):** Set transmittance or weight to $0$ and break the ray marching loop [S5, unofficial].
6.  **Adaptive Spectral Variant:** Compute $q = \max(0, 1 - \max(T_R, T_G, T_B))$ [S6]. If $r < q$, terminate; otherwise, divide $T$ by $1-q$ [S6]. This handles spectral balance when color channels drop at different rates [G].

**Formulas:**
The expected value of the contribution remains unchanged:
$$ E[W'] = (1 - p_{rr}) \cdot 0 + p_{rr} \cdot \frac{E[W]}{p_{rr}} = E[W] $$
where $W$ is the contribution weight, $W'$ is the weighted contribution after the RR step, and $p_{rr}$ denotes the continuation probability [S4, unofficial].

For a fixed factor $D$, the continuation probability is $1/D$, and the transmittance is scaled by $D$:
$$ T_{new} = T_{old} \cdot D $$
if the ray survives the test $r \le 1/D$ [S1, unofficial][S5, unofficial].

**Parameters:**
*   **Threshold ($T_{thresh}$):** The transmittance value below which Russian Roulette is considered. Typical value: $10^{-3}$ [S5, unofficial].
*   **Compensation Factor ($D$):** A positive real number $> 1$ representing the inverse of the continuation probability. Typical values range from 2 to 5 depending on the desired termination frequency [S1, unofficial][S5, unofficial].
*   **Continuation Probability ($p_{rr}$):** The probability of continuing the path. Can be fixed (e.g., $0.5$) or adaptive based on the current weight or transmittance [S4, unofficial][S5, unofficial].

**Edge Cases and Pitfalls:**
*   If the ray does not intersect the volume region, or the intersection length $(t_1 - t_0)$ is zero, the transmission is set to $1.0$ and the color contribution is $0$ to avoid unnecessary computation [S5, unofficial].
*   Simply breaking the loop without compensation introduces bias by removing the contribution of the volume beyond the cutoff point [S5, unofficial].
*   Precision loss can occur if $D$ is excessively large, causing transmittance to overflow or lose dynamic range over many steps [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def russian_roulette(transmittance, d=2.0, threshold=1e-3):
    """
    Applies Russian Roulette to a ray marching loop using a fixed compensation factor D.
    
    Args:
        transmittance: Current accumulated transmittance (float or array-like).
        d: Compensation factor (positive real number > 1).
        threshold: Minimum transmittance to trigger RR check.
        
    Returns:
        terminated: bool, True if ray is terminated.
        transmittance: Updated transmittance if continued, 0.0 if terminated.
    """
    # Check if transmittance is low enough to consider termination
    if transmittance >= threshold:
        return False, transmittance

    # Generate random number in [0, 1]
    r = random.random()

    # Probability of termination is (d-1)/d, probability of continuation is 1/d
    # Terminate if r > 1/d
    if r > 1.0 / d:
        return True, 0.0
    else:
        # Continue, but compensate for the probability of survival
        transmittance *= d
        return False, transmittance

# Usage inside ray marching loop
transmittance = 1.0
num_samples = 100
for _ in range(num_samples):
    # Sample volume density and update transmittance (not part of RR itself)
    # transmittance *= exp(-absorption * step_size)
    
    terminated, transmittance = russian_roulette(transmittance, d=2.0, threshold=1e-3)
    if terminated:
        break
```

## Subtopics

### [Russian Roulette Early Ray Termination](13726-russian-roulette-early-ray-termination.md)
A sophisticated form of early ray termination where rays probabilistically terminate based on accumulated opacity, capitalizing on the human eye’s tolerance to error masked as noise. It replaces deterministic threshold-based cutoffs with a probabilistic scheme that terminates rays at varying accumulated opacities.

## Operating characteristics
*   **Time Complexity:** Reduces the average number of ray marching steps, particularly in dense volumes where transmittance drops quickly [S5, unofficial]. Rendering with Russian Roulette took 161s compared to 2556s without it (biased, max depth 200) [S4, unofficial].
*   **Memory Complexity:** No additional memory overhead beyond standard ray state variables [G].
*   **Strengths:** Maintains unbiased results while significantly speeding up rendering in dense media [S5, unofficial]. Prevents infinite loops or negligible contributions in transparent regions [S5, unofficial].
*   **Limitations:** Adds noise to the image as a cost of removing bias from early termination [S3, unofficial]. High-frequency details may be lost if the threshold is too aggressive [S3, unofficial].
*   **When to use:** Dense volumes where transmittance drops rapidly, or when path lengths are unbounded and computational cost is high [S5, unofficial].

## Background
Russian Roulette originated in Monte Carlo particle-tracing methods to avoid simulating particles with low weights without biasing the results [S2, unofficial]. It was adapted for volume rendering to provide an unbiased alternative to threshold-based early ray termination [S2, unofficial]. The technique is implemented in modern path tracers, such as PBRT, where it is applied to volumetric scattering events [S5, unofficial][S6].

## Sources
[S1] "Volume Rendering for Developers" Group Read Part 1, https://www.youtube.com/watch?v=mZzMVD4LQvk, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S3] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S4] Volumetric Rendering using Path Tracing, https://zydak.github.io/Clouds/index.html, fetched 2026-10-27 (unofficial)
[S5] Ray Marching: Getting it Right!, https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers//ray-marching-get-it-right.html, fetched 2026-10-28 (unofficial)
[S6] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
