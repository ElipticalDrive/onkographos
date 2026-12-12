# Ambient Occlusion via SDF

Also called: AO Ray Marching, Alex Evans AO, Cheap Ambient Occlusion, Normal-direction AO, Proximity-based Occlusion, Ray Marched Ambient Occlusion, Real Ambient Occlusion, SDF AO

## Overview
Ambient Occlusion via SDF approximates the darkening of crevices and contact shadows by sampling the Signed Distance Function (SDF) along the surface normal direction [S1, S2, S3, S4, unofficial]. It solves the problem of computing local occlusion without requiring a separate rendering pass or screen-space buffers, relying instead on the geometric data already available from the ray marcher [S6, unofficial]. It differs from [Ray-marched Shadows](1087-ray-marched-shadows.md), which computes directional shadows from specific light sources, by estimating non-directional ambient occlusion from the environment based on proximity to other geometry [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Surface position $\mathbf{p}$, surface normal $\mathbf{n}$ (derived from $\nabla f(\mathbf{p})$ [G]), and scene SDF function $f(\mathbf{x})$.
*   **Output:** A scalar occlusion factor $A \in [0, 1]$, where 1 is fully lit and 0 is fully occluded.

**Data Structures:**
No complex data structures are required. The computation is performed entirely within the shader execution context using scalar and vector operations.

**Parameters:**
*   $N$: Number of samples/steps. Sources use $N=5$ [S2, S5, unofficial] or $N=20$ [S3, unofficial].
*   $d_i$: Step distances. Sources use fixed offsets with linear growth, e.g., $d_i = 0.02 + 0.12 \cdot i$ [S1, unofficial] or $d_i = 0.02 + 0.18 \cdot i$ [S2, unofficial], or simple linear increments $d_i = 0.08 \cdot i$ [S5, unofficial] or $d_i = i \cdot \delta_t$ [S3, unofficial].
*   $W_i$: Weighting factors for each step. Typical decay: $0.6$ [S1, unofficial] or $0.7$ [S2, S5, unofficial].
*   $M$: Multiplier to amplify the occlusion effect. Typical values: $1.4$ [S2, unofficial] or $2.0$ [S5, unofficial].
*   $P$: Power exponent for the final term (optional, used in some variants to sharpen contrast). Typical value: $40$ [S3, unofficial].

**Algorithm:**
The core idea is to step away from the surface along the normal and compare the expected distance (the step size) with the actual distance to the nearest geometry ($f(\mathbf{x})$) [S5, unofficial]. If $f(\mathbf{x})$ is significantly smaller than the step distance, it indicates that another surface is close, contributing to occlusion [S3, unofficial].

There are two primary formulations found in the sources:

### Variant 1: Weighted Difference (Alex Evans Style)
This method accumulates the difference between the step distance and the SDF value, weighted by an exponential decay [S2, S5, unofficial].

1.  Initialize `occ = 0.0` and `weight = 1.0` [S2, S5, unofficial].
2.  Loop $i$ from $1$ to $N$ [S5, unofficial].
3.  Calculate step distance $d_i$ [S1, S2, S3, S5, unofficial].
4.  Evaluate SDF at $\mathbf{p}_i = \mathbf{p} + \mathbf{n} \cdot d_i$ [S1, S2, S3, S5, unofficial]. Let $h = f(\mathbf{p}_i)$.
5.  Accumulate: `occ += (d_i - h) * weight` [S2, S5, unofficial].
6.  Update weight: `weight *= decay` [S1, S2, S5, unofficial].
7.  Return $\max(0.0, \min(1.0, 1.0 - M \cdot \text{occ}))$ [S2, S5, unofficial].

### Variant 2: Squared Error Decay (Garcia Style)
This method subtracts a squared error term normalized by the step index, assuming that distant samples are less reliable [S3, unofficial].

1.  Initialize `occlusion = 1.0` [S3, unofficial].
2.  Loop $i$ from $N$ down to $1$ [S3, unofficial].
3.  Calculate current distance $dist_i = i \cdot \delta_t$ [S3, unofficial].
4.  Evaluate SDF at $\mathbf{p}_i = \mathbf{p} + \mathbf{n} \cdot dist_i$ [S3, unofficial]. Let $h = f(\mathbf{p}_i)$.
5.  Calculate contribution: $c_i = \frac{(dist_i - h)^2}{i}$ [S3, unofficial].
6.  Update: `occlusion -= c_i` [S3, unofficial].
7.  Return `occlusion` (often raised to a power $P$ for contrast) [S3, unofficial].

**Pseudocode (Variant 1 - Standard):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ambient_occlusion_sdf(p, n, scene_sdf, num_steps=5, step_size=0.08, decay=0.7, multiplier=2.0):
    """
    Computes ambient occlusion by sampling SDF along the normal.
    
    Args:
        p: Surface position vector.
        n: Surface normal vector.
        scene_sdf: Function returning SDF value at a position.
        num_steps: Number of samples to take.
        step_size: Base distance increment per step.
        decay: Weight decay factor per step.
        multiplier: Factor to amplify the occlusion result.
        
    Returns:
        Float in [0.0, 1.0].
    """
    occ = 0.0
    weight = 1.0
    
    for i in range(1, num_steps + 1):
        # Calculate distance for this step
        dist = i * step_size
        
        # Evaluate SDF at the sample point
        sample_point = p + n * dist
        h = scene_sdf(sample_point)
        
        # Accumulate occlusion based on difference between expected distance (dist)
        # and actual distance to geometry (h).
        # If h < dist, geometry is closer than expected, indicating occlusion.
        occ += (dist - h) * weight
        
        # Decay weight for further steps
        weight *= decay
        
    # Clamp result to [0, 1]
    return max(0.0, min(1.0, 1.0 - multiplier * occ))
```

**Pseudocode (Variant 2 - Squared Error):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ambient_occlusion_squared(p, n, scene_sdf, step_dist=0.015, step_nbr=20, power=40):
    """
    Computes ambient occlusion using squared error decay.
    
    Args:
        p: Surface position vector.
        n: Surface normal vector.
        scene_sdf: Function returning SDF value at a position.
        step_dist: Distance increment per step.
        step_nbr: Number of steps.
        power: Exponent to amplify occlusion contrast.
        
    Returns:
        Float in [0.0, 1.0].
    """
    occlusion = 1.0
    
    # Loop from step_nbr down to 1 as per source implementation
    for i in range(step_nbr, 0, -1):
        dist = i * step_dist
        sample_point = p + n * dist
        h = scene_sdf(sample_point)
        
        # Contribution based on squared difference, normalized by step index
        # Denominator 'i' reduces influence of distant samples
        contribution = pow(dist - h, 2) / i
        
        occlusion -= contribution
        
    # Apply power for sharper shadows
    occlusion = pow(occlusion, power)
    
    return max(0.0, min(1.0, occlusion))
```

**Edge Cases and Pitfalls:**
*   **Distant Artifacts:** If the total travel distance ($N \cdot \text{step\_size}$) is too large, distant geometry may contribute to the occlusion term, creating incorrect darkening [S3, unofficial]. The total travel distance should remain short to avoid artifacts from distant surfaces [S3, unofficial].
*   **Precision:** Floating-point precision errors in SDF evaluation can cause noise in the occlusion factor, particularly in tight crevices where $dist \approx h$ [G].
*   **Normal Accuracy:** The method assumes the normal $\mathbf{n}$ accurately represents the local surface orientation [G].

## Subtopics

### [Spherical Ambient Occlusion](4754-spherical-ambient-occlusion.md)
Spherical Ambient Occlusion estimates ambient occlusion by sampling the SDF at points distributed on a sphere around a surface point, then combining these samples to compute an occlusion factor. It differs from the parent method, which compares the SDF value along a single normal direction against an unoccluded expectation, by using a multi-directional spherical probe to capture occlusion from all sides.

### Quick Ambient Occlusion
Quick Ambient Occlusion is a cheap ambient occlusion estimation that uses the number of raymarching steps required to hit a surface as an occlusion factor, without additional computation [S4, unofficial]. It calculates the coefficient as $1 - \frac{i}{\text{Steps}-1}$, where $i$ is the current step index [S4, unofficial]. It is chosen for performance-critical applications where the primary raymarch is already occurring, and it requires no extra SDF evaluations [S4, unofficial].

### Proximity-based Ambient Occlusion via Distance Field Sampling
This variant approximates occlusion by sampling equally spaced points perpendicular to the surface and calculating the weighted sum of deltas of surface distances with distance field distances [S7, unofficial]. It is described as a method to decrease luminosity in creases using the distance field itself rather than Screen Space Ambient Occlusion (SSAO) [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of SDF samples [G].
*   **Memory Complexity:** $O(1)$. No additional buffers or textures are required beyond the SDF evaluation [S6, unofficial].
*   **Performance:** Real-time on modern GPUs. The method adds minimal overhead to the primary raymarch [S4, unofficial].
*   **Strengths:** No separate pass required; uses the same distance function sampled differently [S6, unofficial]; works well for crevices and contact shadows; independent of camera position [S4, unofficial].
*   **Limitations:** Approximate; can produce artifacts if step size is too large (distant geometry influence) [S3, unofficial]; relies on accurate normals [G].

## Background
The method originates from the practical needs of real-time raymarching in WebGL and shader programming [S3, S4, unofficial]. Alex Evans is credited with popularizing the "normal-direction AO" technique using exponential decay weights [S4, unofficial]. Maxime Garcia provided a detailed mathematical formulation using squared error decay in his introductory raymarching tutorials [S3, unofficial]. The technique is widely used in procedural geometry rendering, such as metaballs and fractals, where explicit mesh normals are not available [S6, unofficial].

## Sources
[S1] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S2] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S3] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S4] Volumetric Rendering: Ambient Occlusion, https://www.alanzucconi.com/2016/07/01/ambient-occlusion/, fetched 2026-10-28 (unofficial)
[S5] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S6] Ray Marching and Signed Distance Functions: Sphere Tracing..., https://www.mysimulator.uk/articles/ray-marching/, fetched 2026-10-29 (unofficial)
[S7] (PDF) Raymarching Distance Fields with CUDA - ResearchGate, https://www.researchgate.net/publication/356081826_Raymarching_Distance_Fields_with_CUDA, fetched 2026-10-27 (unofficial)
