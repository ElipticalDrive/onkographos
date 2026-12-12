# FBM Sphere Tracing with BVH Acceleration

Also called: High-level view algorithm of how step size is computed during the FBM loop, Procedural FBM Sphere Tracing

## Overview
This method accelerates the sphere tracing of isosurfaces defined by Fractal Brownian Motion (FBM) noise by computing valid Sphere Distance Bounds (SDB) and adaptive step sizes using a Bounding Volume Hierarchy (BVH) derived from the FBM structure [S1]. It solves the performance bottleneck of evaluating all $N$ octaves at every ray-marching step by allowing early termination of the octave sum when the remaining potential contribution is insufficient to cross the isosurface threshold [S1]. Unlike naive sphere tracing which evaluates the full FBM at every step, this approach reduces the average number of octaves evaluated per step in empty space by allowing early termination [S1]. It builds on [Lighting, Shading, and Visualization](21347-lighting-shading-and-visualization.md) by deriving a procedural BVH directly from the FBM octave cascade [S1].

## How it works
The algorithm computes the FBM value $F$ and a valid step size $step$ for a ray defined by origin $p$ and direction $u$ [S1]. It iterates through $n$ octaves, maintaining a running sum and derivative, while using a BVH to bound the remaining octaves [S1]. If the bound indicates the ray cannot intersect the isosurface, the loop breaks (Early Stop) [S1]. If the bound is tight, it computes a step size using inclusion functions and adaptive Lipschitz constants [S1].

**Inputs:**
*   $p$: Current ray position (vec3) [S1].
*   $n$: Number of octaves in the FBM sum (integer) [S1].
*   $v$: Threshold function (hypertexture), approximated by its 1st order affine Taylor polynomial [S1].
*   $u$: Ray direction (vec3, normalized) [S1].
*   $k$: Early Stop threshold parameter (integer) [S1].
*   $\lambda_{noise}, \gamma_{noise}$: Lipschitz constants for the base noise function (scalar) [S1]. Default: Perlin noise [Per85] with or without abs() [S1].

**Outputs:**
*   $F$: Final FBM value [S1].
*   $step$: Computed step size [S1].

**Data Structures:**
*   $F$: Scalar, current FBM sum [S1].
*   $dF$: Scalar, derivative of FBM along ray $u$ [S1].
*   $BVH$: Scalar, bounding volume of remaining octaves [S1].
*   $inclFuncParams$: Tuple $(BVH, \lambda, dF, \gamma)$ passed to the intersection solver [S1].

**Parameters:**
*   $n$: Typical value 20 (Sponge scene tests) [S1].
*   $k$: Typical values tested: 0, 1, 2, 3 [S1].
*   $\lambda_{Fn}, \gamma_{Fn}$: Global Lipschitz constants for the full FBM [S1].
*   $\lambda_{Fi}, \gamma_{Fi}$: Local Lipschitz constants for the current octave $i$ (Adaptive Lipschitz) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fbm_sphere_tracing(p, n, v, u, k, lambda_Fn, gamma_Fn, lambda_Fi, gamma_Fi):
    # Initialize accumulators
    F = 0.0
    dF = 0.0
    step = 0.0
    lambda_local = lambda_Fn
    gamma_local = gamma_Fn
    
    # Iterate through each octave
    for i in range(1, n + 1):
        # Evaluate current octave and its gradient
        o_i = evaluate_octave(i, p)  # Standard FBM octave evaluation [G]
        o_i_grad = evaluate_octave_gradient(i, p)  # Standard gradient computation [G]
        
        # Add current octave value to F
        F = F + o_i
        
        # Add derivative along ray to dF
        dF = dF + dot(u, o_i_grad)
        
        # Compute Bounding Volume for remaining octaves
        BVH = F + sum_amplitudes(i + 1, n)  # Sum of max amplitudes for remaining octaves [G]
        
        # Determine if step size computation is required
        compStep = (i == n) or (BVH - v(0) < 0)
        
        if compStep:
            # Update Lipschitz constants to local values (Adaptive Lipschitz)
            lambda_local = lambda_Fi
            gamma_local = gamma_Fi
            
            # Prepare inclusion function parameters
            inclFuncParams = (BVH, lambda_local, dF, gamma_local)
            
            # Compute current step size using the inclusion function
            curr_step = intersect(inclFuncParams, v)  # Solves inclusion function for distance [G]
            
            # Update total step size
            step = step + curr_step
            
            # Enforce minimum step size (optional if Sub-stepping is on)
            step = max(step, curr_step)
            
            # Sub-stepping related updates
            p = p + u * curr_step
            F = v(curr_step)  # Update sum per source pseudocode [S1]
            v = v(p)  # Update threshold function [S1]
            dF = dF + gamma_local * curr_step
            dF = max(dF, lambda_local)
            
            # Apply Early Stop+k
            k = k - 1
            if k < 0:
                break
    
    return F, step

# Standard mathematical operations [G]
def dot(a, b): return sum(x * y for x, y in zip(a, b))
```

**Edge Cases and Pitfalls:**
*   **Thread Divergence:** The FBM sum loop may exit earlier for some threads than others due to Early Stop. However, rays from the same warp are spatially coherent, so divergence is typically limited to a single octave [S1].
*   **GPU Memory Usage:** The method avoids $O(n)$ per-thread data storage required by dynamic re-ordering methods [WH96], making it more suitable for fast GPU implementation [S1].
*   **Threshold Approximation:** The threshold function $v(p)$ is approximated by its 1st order (affine) Taylor polynomial. Higher order threshold functions were not implemented as the 1st order approximation showed no noticeable error in tested scenes [S1].
*   **Noise Parameters:** The algorithm requires $\lambda_{noise}$ and $\gamma_{noise}$ for arbitrary noise functions. Default values are based on Perlin noise [Per85] with or without abs() [S1].

## Subtopics

### [FBM Sphere Tracing with Implicit BVH](1901-fbm-sphere-tracing-with-implicit-bvh.md)
This method accelerates the sphere tracing of isosurfaces defined by Fractal Brownian Motion (FBM) noise by treating the cascaded sum of octaves as a dynamic, implicit Bounding Volume Hierarchy (BVH). It progressively evaluates octaves while bounding the remaining potential contribution to determine if the total function value can exceed the isosurface threshold, allowing for early termination and empty space skipping. Unlike naive sphere tracing which evaluates the full FBM at every step, this approach reduces the average evaluation cost in empty space from $O(N)$ to $O(k)$, where $k \ll N$ is the number of octaves required to prove emptiness. It builds on [FBM Sphere Tracing with BVH Acceleration](1728-fbm-sphere-tracing-with-bvh-acceleration.md) by replacing the explicit spatial tree with a procedural hierarchy derived from the FBM structure itself.

## Operating characteristics
*   **Time Complexity:** The average number of octaves evaluated per step in empty space is reduced by allowing early termination [S1].
*   **Memory Complexity:** $O(1)$ per thread, avoiding the $O(n)$ storage required by dynamic re-ordering methods [S1].
*   **Measured Performance:** Tests on an Nvidia RTX 4080 Ti at 1024×1024 resolution on the "Sponge" scene (20-octave Perlin noise FBM) [S1]:
    *   **Ray-marching (Early Stop):** Reduced average octaves from 49,596.3 to 24,252.6 (close view) and 56,577.8 to 10,347.0 (far view) [S1]. Time reduced from 770.0ms to 399.8ms (1.9x speedup) and 843.0ms to 178.4ms (4.7x speedup) [S1].
    *   **Sphere Tracing (Adaptive Lipschitz):** Reduced average steps from 428.1 to 331.7 (close view) and 223.7 to 154.5 (far view) [S1]. Time reduced from 110.2ms to 87.1ms (1.3x speedup) and 42.4ms to 28.3ms (1.5x speedup) over naive [S1].
    *   **Sphere Tracing (Sub-stepping):** Reduced average steps from 331.7 to 265.2 (close view) and 154.5 to 273.0 (far view, steps increased but octaves decreased) [S1]. Time reduced from 87.1ms to 72.5ms (1.2x speedup) and 28.3ms to 22.0ms (1.3x speedup) over Adaptive Lipschitz alone [S1].
    *   **Sphere Tracing (Early Stop + k=1):** Reduced average octaves to 3,815.0 (close view) and 749.6 (far view) [S1]. Time reduced to 65.0ms (1.1x speedup) and 16.7ms (1.4x speedup) over Early Stop only [S1].
*   **Strengths:** Significant performance gains in scenes with large empty spaces or intricate details where early termination is effective. Low memory overhead makes it suitable for GPU implementation [S1].
*   **Limitations:** Performance gain depends on the scene structure and the effectiveness of early termination. Thread divergence can occur but is typically limited [S1].
*   **When to use:** When rendering procedural volumetric noise (FBM) where the cost of evaluating octaves dominates and early termination is possible [S1].
*   **When not to use:** When the scene is fully dense and early termination is rarely triggered, the overhead of BVH computation may not be justified [S1].

## Background
The method was introduced in the paper "Fast sphere tracing of procedural volumetric noise for very large and detailed scenes" [S1]. It was implemented in GLSL fragment shaders and tested on high-end GPUs [S1]. The approach leverages the hierarchical nature of FBM to create a procedural BVH, allowing for adaptive step sizes and early stopping without external acceleration structures [S1].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
