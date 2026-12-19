# Dartmouth Distance Sampling

Also called: PDF for Sampling, Probability Density Function (PDF) for Sampling, Segment-based Distance Sampling

## Overview
Dartmouth Distance Sampling is an importance sampling technique for Monte Carlo integration in volume rendering that matches the probability density function to the exponential transmittance term to cancel it in the light transport integral [S2]. It differs from standard distance sampling by discretizing the ray into segments based on projected box corners, enabling piecewise integration of transmittance within each segment [S2].

## How it works
The method samples a distance $x$ along a camera ray by first selecting a segment (bin) and then sampling a continuous position within that segment [S1, S3, unofficial].

**Inputs and Outputs**
*   **Input**: Ray origin $o$, direction $\omega$, medium extinction coefficient $\sigma_t$, projected box corners $t_{C,1}, t_{C,2}, t_{C,3}$ on the ray, total unoccluded radiance integral $\text{total}$, and light direction [S2].
*   **Output**: Sampled distance $x$ and the corresponding probability density function value $\text{PDF}(x)$ for importance weighting [S2].

**Data Structures**
The ray is divided into segments defined by the intersection of the ray with the bounding box of the medium [S2]. The boundaries are the projected corners $t_{C,i}$ [S2].
*   $t_{C,1}$: Entry point or first corner.
*   $t_{C,2}$: Second corner.
*   $t_{C,3}$: Exit point or third corner.
*   $\mathcal{I}_i$: Integral of transmittance over segment $i$.
*   $\mathcal{I}'_i(x)$: Transmittance at distance $x$ within segment $i$.
*   $d_m(x)$: Distance from point $x$ to the medium boundary in the direction of the light source [S2].

**Steps**
1.  **Segment Selection**: Calculate the probability of selecting segment $i$ based on the ratio of the radiance scattered within that segment to the total maximum radiance [S2].
    $$ P(x \in [t_{C,i-1}, t_{C,i}]) = \frac{\mathcal{I}_i}{\text{total}} $$
    Select segment $i$ using a uniform random number $u_1 \in [0, 1)$ mapped to the cumulative distribution of segments [S2].
2.  **Conditional Distance Sampling**: Given segment $i$, find the exact position within that bin to transition from discrete bins to continuous distance [S1, S3, unofficial]. The conditional probability of selecting a distance $x$ given segment $i$ is equal to the transmittance at that point divided by the integral over transmittance within the segment [S2]:
    $$ P(x|x \in [t_{C,i-1}, t_{C,i}]) = \frac{\mathcal{I}'_i(x)}{\mathcal{I}_i} = \frac{e^{-\sigma_t(x+d_m(x))}}{\mathcal{I}_i} $$
    Sample $x$ by solving for the position where the cumulative transmittance within the segment matches a second random number $u_2 \in [0, 1)$ [G].
3.  **PDF Evaluation**: Compute the final PDF for the sampled point $x$ [S2]:
    $$ \text{PDF}(x) = \frac{\mathcal{I}_i}{\text{total}} \cdot \frac{\mathcal{I}'_i(x)}{\mathcal{I}_i} = \frac{\mathcal{I}'_i(x)}{\text{total}} $$
    Explicitly, for the three segments defined by corners $t_{C,1}, t_{C,2}, t_{C,3}$:
    $$ \text{PDF}(x) = \begin{cases} \frac{\mathcal{I}_1}{\text{total}} \cdot \frac{\mathcal{I}'_1(x)}{\mathcal{I}_1} & x < t_{C,1} \\ \frac{\mathcal{I}_2}{\text{total}} \cdot \frac{\mathcal{I}'_2(x)}{\mathcal{I}_2} & t_{C,1} < x < t_{C,2} \\ \frac{\mathcal{I}_3}{\text{total}} \cdot \frac{\mathcal{I}'_3(x)}{\mathcal{I}_3} & \text{otherwise} \end{cases} \quad (11) $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dartmouth_distance_sampling(ray_origin, ray_direction, sigma_t, box_corners, total_radiance, light_direction, box_min, box_max):
    # Sort projected corners on the ray
    tC = sorted(box_corners)
    tC1, tC2, tC3 = tC[0], tC[1], tC[2]
    segment_bounds = [(0.0, tC1), (tC1, tC2), (tC2, tC3)]

    # Helper: distance from point x along ray to medium boundary in light direction [G]
    def compute_dm(x):
        # Standard ray-box intersection to find exit distance along light_direction [G]
        t_min = -float('inf')
        t_max = float('inf')
        for i in range(3):
            if abs(light_direction[i]) < 1e-8:
                if ray_origin[i] < box_min[i] or ray_origin[i] > box_max[i]:
                    return 0.0
            else:
                t1 = (box_min[i] - ray_origin[i]) / light_direction[i]
                t2 = (box_max[i] - ray_origin[i]) / light_direction[i]
                t_min = max(t_min, min(t1, t2))
                t_max = min(t_max, max(t1, t2))
        return max(0.0, t_max)

    # Helper: transmittance at distance x
    def transmittance(x):
        return math.exp(-sigma_t * (x + compute_dm(x)))

    # Compute segment integrals I_i
    segment_integrals = []
    for start, end in segment_bounds:
        # Numerical integration of transmittance over segment [G]
        n_steps = 100
        dx = (end - start) / n_steps
        integral = 0.0
        for j in range(n_steps):
            x_mid = start + (j + 0.5) * dx
            integral += transmittance(x_mid) * dx
        segment_integrals.append(integral)

    # Step 1: Select segment
    u1 = random.random()
    cumulative = 0.0
    segment_idx = 2
    for i, I_i in enumerate(segment_integrals):
        cumulative += I_i
        if u1 * total_radiance < cumulative:
            segment_idx = i
            break

    # Step 2: Sample within segment
    start, end = segment_bounds[segment_idx]
    I_segment = segment_integrals[segment_idx]
    u2 = random.random()

    # Invert CDF: find x such that integral(start to x) T(t) dt = u2 * I_segment
    target = u2 * I_segment
    low, high = start, end
    for _ in range(50): # Bisection [G]
        mid = (low + high) / 2.0
        cdf_mid = 0.0
        dx = (mid - start) / 50
        for j in range(50):
            x_t = start + (j + 0.5) * dx
            cdf_mid += transmittance(x_t) * dx
        if cdf_mid < target:
            low = mid
        else:
            high = mid
    x = (low + high) / 2.0

    # Step 3: Compute PDF
    pdf = transmittance(x) / total_radiance

    return x, pdf

**Edge Cases and Pitfalls**
*   **Non-constant Distance**: The method deviates if the distance to the box boundary is not constant, i.e., $d_{E,S} \neq d_{E,E}$ [S2].
*   **Exit Point Proximity**: The method fails when the exit point along the camera ray is much closer than the distance from the origin towards the light source [S2].
*   **Smoothness**: The presence of a corner leads to a function that is not smooth with a clear difference in its rate of change around the distance of the projected corners [S2].

```

## Subtopics

### Segment-based Distance Sampling
A variant that explicitly divides the ray into segments based on geometric features (corners) to allow for piecewise analytical integration [S2]. Choose this when the medium is homogeneous and the geometry is convex, allowing for efficient cancellation of the transmittance term [S2].

## Operating characteristics
*   **Time Complexity**: Depends on the complexity of computing the segment integrals $\mathcal{I}_i$ and inverting the CDF [G]. For homogeneous media with simple geometry, these can be analytical, making it $O(1)$ per sample [S2].
*   **Memory Complexity**: $O(1)$, storing only the box corners and precomputed integrals [G].
*   **Strengths**: Perfectly cancels the exponential transmittance term in the integral, reducing variance significantly compared to uniform distance sampling [S2].
*   **Limitations**: Fails or deviates when the distance to the boundary is not constant or when the exit point is very close to the origin relative to the light direction [S2]. The PDF exhibits a kink at segment boundaries due to geometric corners [S2].
*   **When to Use**: Homogeneous media with simple convex bounding volumes where analytical integration of transmittance is feasible [S2].
*   **When Not to Use**: Heterogeneous media or complex geometries where $d_m(x)$ cannot be easily integrated or inverted [S2].

## Background
The method is described in the context of Monte Carlo integration of light transport in homogeneous finite media [S2]. It leverages the geometry of the medium's bounding box to define segments where the transmittance can be integrated analytically [S2].

## Sources
[S1] Volume Rendering: Implementation, https://computergraphics.stackexchange.com/questions/5220/volume-rendering-implementation, fetched 2026-10-26 (unofficial)
[S2] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
[S3] Volume Rendering: Implementation, https://computergraphics.stackexchange.com/questions/5220/volume-rendering-implementation?noredirect=1&lq=1, fetched 2026-10-30 (unofficial)
