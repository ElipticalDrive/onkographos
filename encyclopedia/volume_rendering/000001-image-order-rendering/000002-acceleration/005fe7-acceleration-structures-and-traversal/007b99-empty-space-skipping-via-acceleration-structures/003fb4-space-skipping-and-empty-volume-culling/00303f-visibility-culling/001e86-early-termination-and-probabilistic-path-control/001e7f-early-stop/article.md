# Early Stop

Also called: Early stop+0, Early stop+1

## Overview
Early Stop (ES) is an optimization for sphere tracing procedural volumes that limits computational cost by breaking the evaluation loop of noise frequencies $f_i$ early, based on the position's relation to Bounding Volume Hierarchy (BVH) bounding volumes [S1]. It solves the problem of excessive function evaluations in high-frequency procedural noise by recognizing that if a position is outside a coarse bounding volume, finer frequency contributions cannot affect the isosurface intersection [S1]. Unlike standard sphere tracing which computes all octaves, ES trades a small increase in per-step function evaluations (in variants like ES+1) for a significant reduction in the total number of BVH traversal steps, avoiding the slow convergence and "grazing ray" penalties of ES+0 [S1]. It builds on [Early Termination and Probabilistic Path Control](1791-early-termination-and-probabilistic-path-control.md) by applying early loop breaks specifically to procedural noise evaluation rather than transmittance accumulation [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, isovalue $v$, BVH structure where each level $i$ has an upper bound function $\text{BVH}_{i+}(\mathbf{p})$ and lower bound function $\text{BVH}_{i-}(\mathbf{p})$, and the noise octave functions $f_i(\mathbf{p})$ [S1].
- **Output:** Intersection distance $t$ along the ray, or null if no intersection [G].

**Data Structures:**
- **BVH:** A hierarchy of bounding volumes where level $i$ corresponds to the bounding volume for the noise component $f_i$ [S1]. The upper bound $\text{BVH}_{i+}(\mathbf{p})$ provides a guaranteed upper limit on the value of $f_i$ at position $\mathbf{p}$ [S1].

**Algorithm Steps:**
1. **Initialize:** Start sphere tracing at $t=0$ (or the current ray position) [G].
2. **Sample Position:** Evaluate position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
3. **Determine Minimum Index ($i_{min}$):** Find the smallest index $i$ such that the position is outside the bounding volume for that level, defined as:
   $$ i_{min} = \min\{i \mid \text{BVH}_{i+}(\mathbf{p}) < v\} $$
   If the position is inside the volume and searching for the isosurface, this can equivalently be defined using the lower bound: $\text{BVH}_{i-}(\mathbf{p}) > v$ [S1].
4. **Compute Noise Sum (Early Stop):** Compute the sum of noise functions $F(\mathbf{p}) = \sum_{j=0}^{i_{min}+k} f_j(\mathbf{p})$ [S1]. The loop breaks after computing $f_{i_{min}+k}$ [S1].
   - For standard Early Stop (ES+0), $k=0$ [S1].
   - For Early Stop+1, $k=1$ [S1].
   - Computing $f_i$ and checking $\text{BVH}_{i+}(\mathbf{p})$ can be done concurrently; if $\text{BVH}_{i+}(\mathbf{p}) < v$ during computation, $i_{min}$ is identified and subsequent $f_j$ for $j > i$ are skipped [S1].
5. **Step Size Calculation:** Calculate the step size $\Delta t$ based on the derivative or inclusion function bounds of the computed sum $F(\mathbf{p})$ [G].
6. **Advance Ray:** Update $t \leftarrow t + \Delta t$ [G].
7. **Termination Check:** If $t$ exceeds volume bounds or an intersection is found ($F(\mathbf{p}) \approx v$ within tolerance), terminate and return $t$; otherwise, return to Step 2 [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def early_stop_sphere_trace(ray_origin, ray_direction, isovalue, bvh_upper_funcs, noise_funcs, k=1, max_steps=1000):
    """
    Performs sphere tracing with Early Stop optimization.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, normalized direction of the ray.
        isovalue: float, the threshold value for the isosurface.
        bvh_upper_funcs: list of callables, where bvh_upper_funcs[i](p) returns the upper bound BVH_{i+}(p).
        noise_funcs: list of callables, where noise_funcs[i](p) returns the noise octave f_i(p).
        k: int, number of additional octaves to compute beyond i_min.
        max_steps: int, safety limit for iterations.
        
    Returns:
        float: Intersection distance, or infinity if no intersection.
    """
    t = 0.0
    for _ in range(max_steps):
        p = ray_origin + ray_direction * t
        
        # Find i_min: the first level where the upper bound is below the isovalue
        i_min = 0
        while i_min < len(bvh_upper_funcs) and bvh_upper_funcs[i_min](p) >= isovalue:
            i_min += 1
            
        # Compute noise sum up to i_min + k
        noise_sum = 0.0
        limit = i_min + k
        # Clamp limit to available octaves to prevent index errors
        limit = min(limit, len(noise_funcs) - 1)
        
        for i in range(limit + 1):
            noise_sum += noise_funcs[i](p)
            
        # Check for intersection
        if abs(noise_sum - isovalue) < 1e-4:
            return t
            
        # [G] Standard sphere tracing step size calculation: step = |noise_sum - isovalue| / max_derivative_bound
        step = 0.01 
        t += step
        
    return float('inf')
```

**Parameters:**
- $k$: The number of additional functions to compute beyond $i_{min}$ before breaking the loop. Typical values are $k=0$ (ES+0) or $k=1$ (ES+1) [S1].
- $v$: The isovalue used for comparison against BVH bounds [S1].

**Edge Cases and Pitfalls:**
- **Grazing Rays:** ES+0 ($k=0$) causes slow convergence because it steps safely to the current outer bounding volume and repeats, massively increasing total steps [S1]. This is particularly bad for grazing rays (rays passing close to but not entering a bounding volume) [S1].
- **Step Size Reduction:** Stopping early reduces the number of $f_i$ computed but may result in smaller step sizes, potentially increasing the total number of steps required to converge, which could raise final cost [S1].
- **Diminishing Returns:** Using $k > 1$ provides diminishing returns [S1]. It slightly increases step size but makes convergence issues even less likely [S1]. However, the added cost of computing more $f_i$ is usually not worth the small gains [S1].

## Subtopics

### [Early Stop + k](1938-early-stop-k.md)
An optimization that computes $k$ additional octaves beyond the minimum required by the BVH level. ES+1 is generally recommended as it balances step reduction and computational overhead, avoiding the slow convergence of ES+0 without the diminishing returns of higher $k$.

## Operating characteristics
- **Time Complexity:** Depends on the number of $f_i$ computed per step and the total number of steps [S1]. ES reduces the number of steps by allowing larger step sizes when far from the isosurface, but ES+0 can increase steps due to conservative stepping [S1]. ES+1 typically offers the best performance across diverse scenes [S1].
- **Memory Complexity:** Requires storing the BVH structure [S1]. No additional significant memory overhead compared to standard sphere tracing [S1].
- **Strengths:** Drastically reduces performance loss from grazing rays at negligible cost (for ES+1) [S1]. Efficiently skips unnecessary noise evaluations [S1].
- **Limitations:** ES+0 is inefficient due to slow convergence [S1]. Higher $k$ values offer little benefit [S1].
- **When to use:** Use ES+1 for procedural noise sphere tracing to handle grazing rays and reduce step counts [S1]. Avoid ES+0 unless memory is extremely constrained and scene geometry is simple [S1].

## Background
Early Stop was introduced in the context of fast sphere tracing of procedural volumetric noise for very large and detailed scenes [S1]. It leverages the hierarchical nature of Bounding Volume Hierarchies (BVH) built over noise octaves to prune the computation of fine-scale details when the ray is far from the isosurface or outside coarse bounding volumes [S1]. The method addresses the inefficiency of standard sphere tracing, which evaluates all noise frequencies at every step regardless of their relevance to the current ray position [S1].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
