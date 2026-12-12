# Fractal Noise Sum Optimization

Also called: Fractal Noise Sum

## Overview
Fractal Noise Sum Optimization is a termination criterion for generating fractal noise fields by summing octaves of a base noise function [S1, unofficial]. It solves the problem of unnecessary computation in regions where the remaining noise contribution cannot alter the final rendered color within a specified tolerance [S1, unofficial]. Unlike standard summation which computes all $N$ octaves regardless of local noise magnitude, this method dynamically stops the sum when the theoretical bound of the remaining error is disjoint from or fully contained within the target color interval [S1, unofficial]. This allows for significant speedups on regular grids [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A base noise function $\text{noise}: \mathbb{R}^3 \to \mathbb{R}$ with amplitude $a \in \mathbb{R}^+$ [S1, unofficial].
- Input: Persistence parameter $p \in ]0, 1[$ (typically $1/2$) [S1, unofficial].
- Input: Number of octaves $N \in \mathbb{N}$ [S1, unofficial].
- Input: Target interval $I$ (representing the acceptable range for the final color/value) [S1, unofficial].
- Input: Up to four successive intervals, passed via two vectors containing lower and upper bounds respectively [S1, unofficial].
- Output: The computed fractal noise value and a termination flag indicating if the sum was truncated [S1, unofficial].

**Data Structures:**
- The optimization tracks the current partial sum $f_n(x)$ and the theoretical bounds $[B_{min}, B_{max}]$ of the final result [S1, unofficial].
- Interval vectors are implemented as built-in vector types (e.g., `float4` in GLSL/HLSL) containing up to four elements [S1, unofficial].

**Mathematical Derivation:**
The fractal noise $f_N(x)$ is defined as the sum of $N$ octaves [S1, unofficial]:
$$ f_N(x) = \sum_{i=0}^{N-1} p^i \cdot \text{noise}(2^i \cdot x) $$
Let $f_n(x)$ be the partial sum after $n$ octaves ($n < N$) [S1, unofficial]:
$$ f_n(x) = \sum_{i=0}^{n-1} p^i \cdot \text{noise}(2^i \cdot x) $$
The remaining contribution from octaves $n$ to $N-1$ is bounded by the geometric series of the base amplitude [S1, unofficial]:
$$ |f_N(x) - f_n(x)| \le \sum_{i=n}^{N-1} |p|^i \cdot a = a \cdot \frac{|p|^n}{1 - |p|} $$
Let $D_n = a \cdot \frac{|p|^n}{1 - |p|}$ [S1, unofficial]. The final value $f_N(x)$ is guaranteed to lie within:
$$ [B_{min}, B_{max}] = [f_n(x) - D_n, f_n(x) + D_n] $$

**Algorithm Steps:**
1. Initialize $f_0(x) = 0$ and $n = 0$ [S1, unofficial].
2. For each octave $i$ from $0$ to $N-1$:
   a. Compute the current octave contribution: $v_i = p^i \cdot \text{noise}(2^i \cdot x)$ [S1, unofficial].
   b. Update partial sum: $f_{i+1}(x) = f_i(x) + v_i$ [S1, unofficial].
   c. Calculate the remaining bound $D_{i+1} = a \cdot \frac{|p|^{i+1}}{1 - |p|}$ [S1, unofficial].
   d. Define the current bound range $[B_{min}, B_{max}] = [f_{i+1}(x) - D_{i+1}, f_{i+1}(x) + D_{i+1}]$ [S1, unofficial].
   e. Check termination conditions against the target interval $I$:
      i. **Disjoint Check:** If $I \cap [B_{min}, B_{max}] = \emptyset$, stop the fractal sum as it will not influence the final result [S1, unofficial].
      ii. **Containment Check:** If $[B_{min}, B_{max}] \subset I$, terminate the sum without further verification for additional gain [S1, unofficial].
3. If the loop completes without termination, return $f_N(x)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fractal_noise_optimized(x, N, p, a, I_lower, I_upper, noise):
    """
    x: vector (float3)
    N: int (number of octaves)
    p: float (persistence, 0 < p < 1)
    a: float (base amplitude)
    I_lower, I_upper: vector (float4) representing up to 4 target intervals
    noise: base noise function (e.g., simplex noise)
    """
    current_sum = 0.0
    
    for i in range(N):
        octave_val = p ** i * noise(2 ** i * x)
        current_sum += octave_val
        
        remaining_bound = a * (p ** (i + 1)) / (1 - p)
        
        b_min = current_sum - remaining_bound
        b_max = current_sum + remaining_bound
        
        for k in range(4):
            if I_lower[k] >= I_upper[k]:
                continue
                
            interval_low = I_lower[k]
            interval_high = I_upper[k]
            
            if b_max < interval_low or b_min > interval_high:
                return current_sum, True 
                
            if b_min >= interval_low and b_max <= interval_high:
                return current_sum, True 

    return current_sum, False
```

**Edge Cases and Pitfalls:**
- **GPU Warps:** Disabling the second verification (containment check) may break GPU warps, negatively impacting performance [S1, unofficial].
- **Non-windowed Noise:** If the user requests non-windowed (unbounded) noise, the verification costs may exceed the savings, making the optimization detrimental [S1, unofficial].
- **Precision:** The bound calculation assumes the base noise is strictly bounded by $a$ [S1, unofficial]. If the base noise implementation has outliers or precision errors, the bounds may be invalid [G].

## Subtopics

### Hypertexture Integration
A specific application of Fractal Noise Sum Optimization in the context of 3D hypertextures, which consist of a dense core, empty space, and a semi-transparent interface layer [S1, unofficial]. The optimization result provides additional semantic information: if the sum is interrupted, the point $x$ is guaranteed to be either in the dense core or in empty space, not in the interface [S1, unofficial]. This allows the rendering engine (e.g., GigaVoxels) to mark voxel bricks in the core as 'terminal' (avoiding subdivision calculations) and bricks outside the hypertexture as 'empty' (saving cache memory and rendering time) [S1, unofficial].

## Operating characteristics
- **Performance:** On a regular grid, the optimization allows generating noise five times faster than standard summation [S1, unofficial].
- **Complexity:** Time complexity is $O(N)$ in the worst case (no early termination), but average case is significantly lower depending on the distribution of noise values relative to the target interval $I$ [G]. Memory complexity is $O(1)$ per voxel, plus storage for the interval vectors [G].
- **Strengths:** Significant speedup on regular grids; reduces cache pressure in hierarchical voxel structures (hypertextures); works on both CPU and GPU [S1, unofficial].
- **Limitations:** Overhead of interval checks may negate benefits for non-windowed noise or highly irregular sampling patterns; requires careful tuning of persistence and amplitude to ensure bounds are tight enough to trigger termination [S1, unofficial].
- **When to use:** When generating procedural volumes for ray marching or voxel rendering where color/value thresholds are known, and the scene contains large uniform regions (cores/empty space) [G].
- **When not to use:** When the full detail of the noise field is required regardless of color thresholds, or when the overhead of interval checks outweighs the savings (e.g., very small $N$ or sparse sampling) [G].

## Background
The method was developed for the GigaVoxels rendering engine to efficiently generate procedural noise for hypertextures [S1, unofficial]. It builds on the concept of Fractal Brownian Motion (fBm) via octave summation [S1, unofficial]. The optimization technique was presented in prior work [3] (cited within [S1, unofficial]) and implemented in tools for the GigaVoxels engine, supporting both CPU and GPU execution [S1, unofficial]. The specific application to hypertextures leverages the octree structure of GigaVoxels to propagate termination information to cache management [S1, unofficial].

## Sources
[S1] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
