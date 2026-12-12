# Volumetric Density Generation

Also called: Heterogeneous Volume Density Generation, Procedural Density Generation via Noise and Thresholding, getDensity

## Overview
Volumetric Density Generation creates a patchy, heterogeneous volumetric density field from procedural noise by applying a power function and a threshold to sparse regions [S1, unofficial]. It distinguishes itself from its siblings by using a specific sequence of fractal Brownian motion (FBM) evaluation, range remapping, power function application, and thresholding to generate density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: A 3D position vector $\mathbf{p}$, a base density multiplier $D_{\text{base}}$, FBM scale $S$, FBM octaves $O$, power exponent $E$, and threshold $T$ [S1, unofficial].
*   Output: A scalar density value $d \in [0, 1]$ [S1, unofficial].

**Data Structures:**
*   $\mathbf{p}$: `Vector3D` (x, y, z) [S1, unofficial].
*   $D_{\text{base}}$: `float` (default 0.8) [S1, unofficial].
*   $S$: `float` (default 3.0) [S1, unofficial].
*   $O$: `int` (default 2) [S1, unofficial].
*   $E$: `float` (default 2.5) [S1, unofficial].
*   $T$: `float` (default 0.15) [S1, unofficial].

**Steps:**
1.  Compute the fractal Brownian motion (FBM) noise at position $\mathbf{p}$ with scale $S$ and octaves $O$:
    $$ n = \text{FBM}(\mathbf{p}, S, O) $$
    The noise value $n$ is in the range $[-1, 1]$ [S1, unofficial].
2.  Remap the noise from $[-1, 1]$ to $[0, 1]$:
    $$ n' = n \cdot 0.5 + 0.5 $$
3.  Apply a power function with exponent $E$ to create sparse regions near zero:
    $$ d = (n')^E $$
4.  Threshold the density: if $d < T$, set $d = 0.0$ [S1, unofficial].
5.  Scale by the base density:
    $$ d = d \cdot D_{\text{base}} $$
6.  Clamp the result to $[0, 1]$:
    $$ d = \max(0.0, \min(1.0, d)) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_density(pos, base_density=0.8, scale=3.0, octaves=2, exponent=2.5, threshold=0.15):
    # Evaluate FBM noise using standard octave summation [G]
    noise = 0.0
    amplitude = 1.0
    frequency = 1.0
    for _ in range(octaves):
        noise += amplitude * noise3d(pos * frequency * scale)
        amplitude *= 0.5
        frequency *= 2.0
        
    # Step 2: Remap from [-1, 1] to [0, 1]
    noise = noise * 0.5 + 0.5
    
    # Step 3: Apply power function
    density = noise ** exponent
    
    # Step 4: Threshold
    if density < threshold:
        density = 0.0
        
    # Step 5: Scale by base density
    density *= base_density
    
    # Step 6: Clamp to [0, 1]
    return max(0.0, min(1.0, density))
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Volume Cloud Generation Pipeline](8286-volume-cloud-generation-pipeline.md)
Generates a patchy, volumetric density field for cloud simulation by applying procedural noise functions with domain warping and edge constraints. It distinguishes itself by incorporating multi-scale domain warping, specific boundary envelope functions, and dual-style (realistic/cartoon) noise lattices to produce organic, non-repeating cloud structures.

## Operating characteristics
Not given in the sources.

## Background
The method is described in [S1, unofficial]. The specific sequence of FBM, remapping, power function, and thresholding is used to generate heterogeneous volume density [S1, unofficial].

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
