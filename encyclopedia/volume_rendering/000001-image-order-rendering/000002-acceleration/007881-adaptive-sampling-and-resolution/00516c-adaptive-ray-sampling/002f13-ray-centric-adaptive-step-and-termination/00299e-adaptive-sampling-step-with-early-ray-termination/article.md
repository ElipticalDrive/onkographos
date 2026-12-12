# Adaptive Sampling Step with Early Ray Termination

Also called: Pas d'échantillonnage volumique et arrêt précoce

## Overview
This method optimizes volume rendering by dynamically reducing sampling frequency for distant data and terminating ray evaluation once total opacity is reached [S1, unofficial]. It differs from fixed-step methods by modulating the step size based on distance and from naive early termination by batching opacity checks to spatial bricks rather than individual samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $O$ and direction $D$; Volume data organized into spatial bricks; 3D pre-integrated transfer function texture $T_{pre}$; Viewpoint position $V$ [S1, unofficial].
*   **Output:** Final pixel color $C$ and opacity $\alpha$ [G].

**Data Structures:**
*   **Brick:** A spatial subdivision of the volume used for traversal and batched accumulation [S1, unofficial].
*   **Pre-integrated Transfer Function:** A 3D texture indexed by optical depth and density, storing pre-composed color and opacity values to handle varying sampling frequencies while maintaining constant brightness [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Initialization:** Initialize accumulated color $C_{acc} = (0,0,0,0)$ and accumulated opacity $\alpha_{acc} = 0$ [G]. Set current ray position $P = O$ [G].
2.  **Brick Traversal:** Intersect the ray with the spatial hierarchy (bricks) [S1, unofficial]. For each intersected brick:
    a.  **Adaptive Step Calculation:** Compute the distance $d$ from the sample point $P$ to the viewpoint $V$. Calculate the adaptive step size $\Delta t$ based on $d$ [S1, unofficial].
    b.  **Sample Accumulation:** Sample the volume within the brick using the adaptive step size $\Delta t$. Query $T_{pre}$ with the segment's optical depth and density to compute the color $\Delta C$ and opacity $\Delta \alpha$ contribution [S1, unofficial].
    c.  **Update Accumulators:**
        $$ \alpha_{acc} = \alpha_{acc} + \Delta \alpha \cdot (1 - \alpha_{acc}) $$
        $$ C_{acc} = C_{acc} + \Delta C \cdot (1 - \alpha_{acc}) $$
    d.  **Early Termination Check:** After accumulating the entire brick (not after every individual sample), check if $\alpha_{acc} \geq 1.0$ [S1, unofficial]. If true, terminate the ray evaluation immediately and return $C_{acc}$ [S1, unofficial].
3.  **Final Output:** If the ray exits the volume without reaching total opacity, return $C_{acc}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_sampling_early_termination(ray_origin, ray_direction, viewpoint, bricks, preintegrated_tf):
    acc_color = (0.0, 0.0, 0.0, 0.0)
    acc_alpha = 0.0
    current_pos = ray_origin
    
    for brick in bricks:
        # 1. Adaptive Step Calculation
        distance = magnitude(current_pos - viewpoint)
        step_size = compute_adaptive_step(distance)  # Not given in the sources.
        
        # 2. Sample Accumulation
        # Query 3D pre-integrated TF with segment optical depth and density
        delta_color, delta_alpha = sample_segment(brick, current_pos, step_size, preintegrated_tf)
        
        # 3. Update Accumulators
        acc_alpha = acc_alpha + delta_alpha * (1.0 - acc_alpha)
        acc_color = acc_color + delta_color * (1.0 - acc_alpha)
        
        # 4. Early Termination Check (after entire brick)
        if acc_alpha >= 1.0:
            return acc_color
            
        current_pos = current_pos + ray_direction * step_size
        
    return acc_color
```

**Parameters:**
*   **Distance Threshold:** Determines the transition from dense to sparse sampling. Not given in the sources. [S1, unofficial]
*   **Opacity Threshold:** Typically 1.0. [S1, unofficial]

**Pitfalls:**
*   **Opacity Inconsistency:** Using an adaptive step size with a standard transfer function (assuming constant step size) causes inconsistency in opacity accumulation and brightness [S1, unofficial]. This is mitigated by using a 3D pre-integrated transfer function [S1, unofficial].
*   **Performance Overhead:** Dynamic tests for early termination have a performance cost. Checking after every sample is inefficient; checking after each brick balances early exit benefit with computational overhead [S1, unofficial].

## Subtopics

### [Adaptive Sampling with Monotonically Decreasing Density Function](5388-adaptive-sampling-with-monotonically-decreasing-density-func.md)
This method determines sampling density along a ray using a monotonically decreasing function of distance from the eye, simulating photographic clarity where distant objects are vague (sparse sampling) and close objects are clear (dense sampling).

## Operating characteristics
*   **Performance:** Provides good performance on GPUs like the G80 by allowing more threads to overlap texture access latency and reducing the number of samples for distant data [S1, unofficial].
*   **Quality:** Maintains constant brightness and better rendering quality through 3D pre-integrated transfer functions [S1, unofficial].
*   **Limitations:** Dynamic early termination tests incur performance overhead, necessitating brick-level checks rather than per-sample checks [S1, unofficial].

## Background
This method addresses the rendering of distant data by decreasing sampling frequency based on distance to the viewpoint [S1, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
