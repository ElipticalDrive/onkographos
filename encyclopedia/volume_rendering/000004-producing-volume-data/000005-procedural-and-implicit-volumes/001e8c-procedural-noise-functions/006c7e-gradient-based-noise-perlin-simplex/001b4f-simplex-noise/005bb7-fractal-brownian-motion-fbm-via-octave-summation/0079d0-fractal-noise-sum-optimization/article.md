# Fractal Noise Sum Optimization

Also called: Fractal Noise Sum

## Overview
Fractal Noise Sum Optimization is a termination criterion for generating fractal noise fields (specifically Fractal Brownian Motion) by summing octaves of a base noise function. It solves the problem of unnecessary computation in regions where the remaining noise contribution cannot alter the final rendered color within a specified tolerance [S1, unofficial]. Unlike standard summation which computes all $N$ octaves regardless of local noise magnitude, this method dynamically stops the sum when the theoretical bound of the remaining error is disjoint from or fully contained within the target color interval, allowing for significant speedups on regular grids [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A base noise function $\text{noise}: \mathbb{R}^3 \to \mathbb{R}$ with amplitude $a \in \mathbb{R}^+$.
- Input: Persistence parameter $p \in ]0, 1[$ (typically $1/2$) [S1, unofficial].
- Input: Number of octaves $N \in \mathbb{N}$.
- Input: Target interval $I$ (representing the acceptable range for the final color/value).
- Input: Up to four successive intervals, passed via two vectors (lower bounds and upper bounds) [S1, unofficial].
- Output: The computed fractal noise value $f_N(x)$ and a termination flag indicating if the sum was truncated.

**Data Structures:**
- The optimization relies on tracking the current partial sum $f_n(x)$ and the theoretical bounds $[B_{min}, B_{max}]$ of the final result.
- Interval vectors are implemented as built-in vector types (e.g., `float4` in GLSL/HLSL) containing up to four elements [S1, unofficial].

**Mathematical Derivation:**
The fractal noise $f_N(x)$ is defined as the sum of $N$ octaves:
$$ f_N(x) = \sum_{i=0}^{N-1} p^i \cdot \text{noise}(2^i \cdot x) $$
Let $f_n(x)$ be the partial sum after $n$ octaves ($n < N$):
$$ f_n(x) = \sum_{i=0}^{n-1} p^i \cdot \text{noise}(2^i \cdot x) $$
The remaining contribution from octaves $n$ to $N-1$ is bounded. Since $|\text{noise}(y)| \le a$, the absolute error $|f_N(x) - f_n(x)|$ is:
$$ |f_N(x) - f_n(x)| = \left| \sum_{i=n}^{N-1} p^i \cdot \text{noise}(2^i \cdot x) \right| \le \sum_{i=n}^{N-1} |p|^i \cdot a $$
This is a geometric series sum:
$$ \sum_{i=n}^{N-1} |p|^i \cdot a = a \cdot |p|^n \cdot \frac{1 - |p|^{N-n}}{1 - |p|} < a \cdot \frac{|p|^n}{1 - |p|} $$
Let $D_n = a \cdot \frac{|p|^n}{1 - |p|}$. The final value $f_N(x)$ is guaranteed to lie within:
$$ [B_{min}, B_{max}] = [f_n(x) - D_n, f_n(x) + D_n] $$

**Algorithm Steps:**
1. Initialize $f_0(x) = 0$ and $n = 0$.
2. For each octave $i$ from $0$ to $N-1$:
   a. Compute the current octave contribution: $v_i = p^i \cdot \text{noise}(2^i \cdot x)$.
   b. Update partial sum: $f_{i+1}(x) = f_i(x) + v_i$.
   c. Calculate the remaining bound $D_{i+1} = a \cdot \frac{|p|^{i+1}}{1 - |p|}$.
   d. Define the current bound range $[B_{min}, B_{max}] = [f_{i+1}(x) - D_{i+1}, f_{i+1}(x) + D_{i+1}]$.
   e. Check termination conditions against the target interval $I$:
      i. **Disjoint Check:** If $I \cap [B_{min}, B_{max}] = \emptyset$, the remaining noise cannot affect the result. Terminate and return $f_{i+1}(x)$ [S1, unofficial].
      ii. **Containment Check:** If $[B_{min}, B_{max}] \subset I$, the final result is guaranteed to be within $I$ regardless of further octaves. Terminate without further verification for performance gain [S1, unofficial].
3. If the loop completes without termination, return $f_N(x)$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fractal_noise_optimized(x, N, p, a, I_lower, I_upper):
    """
    x: vector (float3)
    N: int (number of octaves)
    p: float (persistence, 0 < p < 1)
    a: float (base amplitude)
    I_lower, I_upper: vector (float4) representing up to 4 target intervals
    """
    current_sum = 0.0
    # Precompute geometric series factor for remaining bound
    # D_n = a * p^n / (1 - p)
    
    for i in range(N):
        # Compute octave contribution
        # noise function returns value in [-a, a]
        octave_val = p ** i * noise(2 ** i * x)
        current_sum += octave_val
        
        # Calculate remaining bound D
        # Using geometric series sum for remaining terms from i+1 to N-1
        # Sum = a * p^(i+1) * (1 - p^(N-i-1)) / (1 - p)
        # Upper bound approximation (infinite series) is sufficient for termination logic
        # D = a * p^(i+1) / (1 - p)
        remaining_bound = a * (p ** (i + 1)) / (1 - p)
        
        b_min = current_sum - remaining_bound
        b_max = current_sum + remaining_bound
        
        # Check against all provided intervals
        for k in range(4):
            # Check if interval k is valid (not empty)
            if I_lower[k] >= I_upper[k]:
                continue
                
            interval_low = I_lower[k]
            interval_high = I_upper[k]
            
            # Condition 1: Disjoint
            # If max of bound range < min of interval OR min of bound range > max of interval
            if b_max < interval_low or b_min > interval_high:
                return current_sum, True # Terminated early
            
            # Condition 2: Containment
            # If bound range is fully inside interval
            if b_min >= interval_low and b_max <= interval_high:
                return current_sum, True # Terminated early

    return current_sum, False
```

**Edge Cases and Pitfalls:**
- **GPU Warps:** Disabling the second verification (containment check) may break GPU warps, negatively impacting performance [S1, unofficial].
- **Non-windowed Noise:** If the user requests non-windowed (unbounded) noise, the verification costs may exceed the savings, making the optimization detrimental [S1, unofficial].
- **Precision:** The bound calculation assumes the base noise is strictly bounded by $a$. If the base noise implementation has outliers or precision errors, the bounds may be invalid.

## Subtopics

### Hypertexture Integration
A specific application of Fractal Noise Sum Optimization in the context of 3D hypertextures, which consist of a dense core, empty space, and a semi-transparent interface layer [S1, unofficial]. The optimization result provides additional semantic information: if the sum is interrupted, the point $x$ is guaranteed to be either in the dense core or in empty space, not in the interface [S1, unofficial]. This allows the rendering engine (e.g., GigaVoxels) to mark voxel bricks in the core as 'terminal' (avoiding subdivision calculations) and bricks outside the hypertexture as 'empty' (saving cache memory and rendering time) [S1, unofficial].

## Operating characteristics
- **Performance:** On a regular grid, the optimization allows generating noise five times faster than standard summation [S1, unofficial].
- **Complexity:** Time complexity is $O(N)$ in the worst case (no early termination), but average case is significantly lower depending on the distribution of noise values relative to the target interval $I$. Memory complexity is $O(1)$ per voxel, plus storage for the interval vectors.
- **Strengths:** Significant speedup on regular grids; reduces cache pressure in hierarchical voxel structures (hypertextures); works on both CPU and GPU [S1, unofficial].
- **Limitations:** Overhead of interval checks may negate benefits for non-windowed noise or highly irregular sampling patterns; requires careful tuning of persistence and amplitude to ensure bounds are tight enough to trigger termination [S1, unofficial].
- **When to use:** When generating procedural volumes for ray marching or voxel rendering where color/value thresholds are known, and the scene contains large uniform regions (cores/empty space).
- **When not to use:** When the full detail of the noise field is required regardless of color thresholds, or when the overhead of interval checks outweighs the savings (e.g., very small $N$ or sparse sampling).

## Background
The method was developed for the GigaVoxels rendering engine to efficiently generate procedural noise for hypertextures [S1, unofficial]. It builds on the concept of Fractal Brownian Motion (fBm) via octave summation. The optimization technique was presented in prior work [3] (cited within [S1, unofficial]) and implemented in tools for the GigaVoxels engine, supporting both CPU and GPU execution [S1, unofficial]. The specific application to hypertextures leverages the octree structure of GigaVoxels to propagate termination information to cache management [S1, unofficial].

## Sources
[S1] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
