# Optimized Monte Carlo Integrator

Also called: Cached Monte Carlo Integration, Optimized Monte Carlo Integration, Variable Caching Integrator

## Overview
The Optimized Monte Carlo Integrator computes radiance scattered inside a homogeneous, box-shaped participating medium from a collimated light source towards the camera [S1]. It solves the problem of redundant geometric traversal in single-scattering estimation by caching segment properties and using importance sampling proportional to the geometry-dependent transmittance [S1]. It sets itself apart from standard ray marching by pre-computing a cumulative distribution histogram of trapezoidal segments to select interaction points directly, and from Delta Tracking by exploiting the specific convex geometry of a box to allow analytic integration of unoccluded paths [S1].

## How it works
**Inputs:** Camera ray origin $p_o$ and direction $\omega_o$, light direction $\omega_i$ (collimated), medium extinction coefficient $\sigma_t$, scattering coefficient $\sigma_s$, phase function $f(\omega_i, \omega_o)$, box geometry, number of samples $N_{sample}$, and incident light radiance $L_i$ [S1].

**Outputs:** Estimated radiance $L$ [S1].

**Data Structures:** Segment Cache Matrix $K$ (rows $s$ store upper bound integral part $1-E_u$, slope $\sigma_t c$, segment size $t_{C,B}-t_{C,S}$, and starting position $t_{C,S}$), Cumulative Histogram $H$, Multiplicative Weights $D$, and Summands $M$, all of size $N_{seg}$ (number of trapezoidal segments) [S1].

**Steps:**

1. **Geometry Traversal and Caching:** Break down the geometry of the medium into trapezoid-shaped segments by traversing the edges of the box from corner to corner to connect the incident and outgoing exit points from the medium [S1]. Cache segment parameters into $K$: $K_{s,1} = 1 - E_u$, $K_{s,2} = \sigma_t c$, $K_{s,3} = t_{C,B} - t_{C,S}$, $K_{s,4} = t_{C,S}$ [S1].
2. **Build Cumulative Distribution:** Compute segment selection probability $G_k = T_k / T_{total}$ [S1]. Compute multiplicative weight $D_k = 1/G_k$ [S1]. Compute summand $M_k = -H_{k-1} \cdot D_k$ (with $H_0 = 0$) [S1]. Build cumulative histogram $H_k \leftarrow \sum_{i=1}^k G_i$ [S1].
3. **Sampling Loop (for $n = 1$ to $N_{sample}$):** Draw uniform random value $r \in [0, 1]$ [S1]. Select segment $s$ by comparing $r$ against histogram step functions: $s \leftarrow \text{step}(H_1, r) + \text{step}(H_2, r)$ [S1]. Transform sample into segment coordinates: $r_s \leftarrow r \cdot D_s + M_s$ [S1]. Sample distance $t$ along the camera ray within segment $s$ using importance sampling derived from the analytic integration; the exponential transmittance is cancelled by the PDF [S1]. Accumulate visibility: $V_{total} \leftarrow V_{total} + V(p_o - t \omega_o)$, where $V$ is the visibility function (1 if unoccluded, 0 otherwise) [S1].
4. **Final Radiance Computation:** Compute $L = \frac{1}{N_{sample}} \sigma_s f(\omega_i, \omega_o) V_{total} T_{total} L_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def optimized_monte_carlo_integrator(p_o, omega_o, omega_i, sigma_t, sigma_s, f, box, N_sample, L_i):
    # 1. Geometry traversal and caching [S1]
    segments = []
    # Traverse box edges from corner to corner to connect light and camera exit points [S1]
    # Not given in the sources.
    for seg in traverse_box_edges(box, p_o, omega_o, omega_i):
        segments.append(seg)

    K = []  # Cache matrix
    G = []  # Selection probabilities
    H = []  # Cumulative histogram
    D = []  # Multiplicative weights
    M = []  # Summands

    # Compute total transmittance as normalization factor [S1]
    T_total = sum(s.T_s for s in segments)
    
    for s in segments:
        # Cache segment parameters [S1]
        K.append([1.0 - s.E_u, sigma_t * s.c, s.t_C_B - s.t_C_S, s.t_C_S])
        G.append(s.T_s / T_total)

    # Build cumulative distribution [S1]
    H_prev = 0.0
    for k in range(len(G)):
        D.append(1.0 / G[k])
        M.append(-H_prev * D[k])
        H_prev += G[k]
        H.append(H_prev)

    # 2. Sampling loop [S1]
    V_total = 0.0
    for n in range(N_sample):
        r = random.uniform(0.0, 1.0)  # [S1]
        # Select segment s by comparing r against histogram step functions [S1]
        s = find_segment_index(H, r)
        r_s = r * D[s] + M[s]  # [S1]

        # Sample distance t along camera ray using importance sampling [S1]
        # PDF cancels exponential transmittance [S1]
        # Not given in the sources.
        t = sample_distance_in_segment(r_s, K[s])

        # Accumulate visibility [S1]
        V_total += visibility_function(p_o, t, omega_o)

    # 3. Final radiance computation [S1]
    L = (1.0 / N_sample) * sigma_s * f(omega_i, omega_o) * V_total * T_total * L_i
    return L

def traverse_box_edges(box, p_o, omega_o, omega_i):
    # Not given in the sources.
    # Returns list of segment objects with attributes: E_u, c, t_C_B, t_C_S, T_s
    pass

def find_segment_index(H, r):
    # Implements step(H1, r) + step(H2, r) logic via linear scan [S1]
    for i, h in enumerate(H):
        if r <= h:
            return i
    return len(H) - 1

def visibility_function(origin, t, direction):
    # Returns 1.0 for unoccluded paths as the method focuses on unoccluded integration [S1]
    return 1.0

def sample_distance_in_segment(r_s, K_s):
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Single Scattering Assumption:** The analytic integration and the specific ratio estimator formulation are exact only for single scattering [S1].
*   **Box Geometry:** The method relies on the medium being a convex box [S1].
*   **Precision:** The calculation of $M_k$ involves subtraction of potentially large numbers if $H_{k-1}$ is large and $D_k$ is large; care must be taken with floating-point precision in the histogram construction [G].

## Subtopics

### [Backward Monte Carlo](15115-backward-monte-carlo.md)
Backward Monte Carlo (BMC) traces photons from the camera to the light source, offering stability for in-situ rendering inside the medium compared to Forward Monte Carlo (FMC). It avoids the $|V_{s \to c}|^{-2}$ variance explosion inherent in FMC when the camera is inside the scattering medium because the light source (e.g., sun) is effectively at infinity. While the Optimized Monte Carlo Integrator described above is a forward-looking optimization for box geometries, BMC is a general strategy for handling the geometry term variance in participating media.

### Rushmeier's Zonal-Monte Carlo Method
A hybrid approach where a zonal method is used in a first pass to compute source radiances, followed by a Monte Carlo second pass in the rendering step to handle anisotropy for the single scattering approximation, accounting for one extra directional bounce [S2]. This differs from the pure Optimized Monte Carlo Integrator by separating the radiance computation from the directional scattering approximation.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Delivers significant performance improvements over ray marching for real-time applications [S1].
*   **Strengths:** Eliminates redundant geometric calculations per sample; exact analytic integration for unoccluded paths reduces variance; suitable for real-time rendering [S1].
*   **Limitations:** Restricted to homogeneous, box-shaped media; primarily designed for single scattering; collimated light sources only [S1].
*   **When to use:** Real-time rendering of light shafts in homogeneous fog/clouds within a defined volume [S1].
*   **When not to use:** Heterogeneous media, multiple scattering, non-box geometries, or point lights [G].

## Background
The method was introduced in "Collimated Whole Volume Light Scattering in Homogeneous Finite Media" [S1]. It was developed to address the computational cost of ray marching in real-time rendering applications [S1]. The work combines analytic integration of unoccluded single scattering, importance sampling matching the geometry-dependent transmittance, and variable caching to optimize the Monte Carlo integration process [S1].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
