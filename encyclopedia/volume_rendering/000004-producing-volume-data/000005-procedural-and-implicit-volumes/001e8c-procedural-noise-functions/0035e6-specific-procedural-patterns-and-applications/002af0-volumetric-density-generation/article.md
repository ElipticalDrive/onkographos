# Volumetric Density Generation

Also called: Heterogeneous Volume Density Generation, Procedural Density Generation via Noise and Thresholding, getDensity

## Overview
Volumetric Density Generation creates a patchy, heterogeneous volumetric density field from procedural noise by applying a power function and a threshold [S1, unofficial]. It solves the problem of generating large-scale atmospheric phenomena or organic volume structures without requiring pre-computed voxel data or external texture maps [S1, unofficial]. It distinguishes itself from its siblings by combining fractal Brownian motion (FBM) noise, value remapping, a power function, and thresholding to produce non-repeating, organic structures [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D position `pos` (float3), a base density multiplier `base_density` (float, default 0.8), FBM scale `scale` (float, default 3.0), FBM octaves `octaves` (int, default 2), power exponent `exponent` (float, default 2.5), and threshold `threshold` (float, default 0.15) [S1, unofficial].
- Output: A single float density value in the range [0, 1] [S1, unofficial].

**Data Structures:**
No persistent data structures are required; the method is stateless and computes density on-the-fly for any given 3D coordinate [G].

**Steps:**
1. **Compute FBM Noise:** Calculate the fractal Brownian motion noise value at `pos` using the specified `scale` and `octaves` [S1, unofficial].
   $$ noise = \text{FBM}(pos, scale, octaves) $$
2. **Remap Noise:** Map the noise value from the range [-1, 1] to [0, 1] [S1, unofficial].
   $$ noise = noise \times 0.5 + 0.5 $$
3. **Apply Power Function:** Raise the remapped noise to the power of `exponent` to create sparse regions near zero, enhancing the patchy appearance [S1, unofficial].
   $$ density = noise^{exponent} $$
4. **Thresholding:** If the density is below the `threshold`, set it to zero to create voids [S1, unofficial].
   $$ \text{if } density < threshold: density = 0.0 $$
5. **Scale and Clamp:** Multiply by `base_density` and clamp the result to the range [0, 1] [S1, unofficial].
   $$ density = density \times base\_density $$
   $$ density = \max(0.0, \min(1.0, density)) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def noise_3d(x, y, z):
    # Standard deterministic 3D value noise [G]
    h = (x * 2654435761) ^ (y * 2246822519) ^ (z * 3266489917)
    return ((h & 0xFFFFFFFF) % 10000) / 10000.0 * 2.0 - 1.0

def fbm(pos, scale, octaves):
    # Standard fractal Brownian motion composition [G]
    value = 0.0
    amplitude = 1.0
    frequency = 1.0
    for _ in range(octaves):
        value += amplitude * noise_3d(pos.x * frequency, pos.y * frequency, pos.z * frequency)
        amplitude *= 0.5
        frequency *= 2.0
    return value

def get_density(pos, base_density=0.8, scale=3.0, octaves=2, exponent=2.5, threshold=0.15):
    noise = fbm(pos, scale, octaves)
    noise = noise * 0.5 + 0.5
    density = pow(noise, exponent)
    if density < threshold:
        density = 0.0
    density = density * base_density
    density = max(0.0, min(1.0, density))
    return density
```

**Parameters:**
- `base_density`: Multiplier for final density. Default: 0.8 [S1, unofficial].
- `scale`: FBM scale parameter. Default: 3.0 [S1, unofficial].
- `octaves`: Number of FBM octaves. Default: 2 [S1, unofficial].
- `exponent`: Power function exponent. Default: 2.5 [S1, unofficial].
- `threshold`: Density threshold for voids. Default: 0.15 [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Floating-point precision may affect the thresholding boundary; use robust comparisons [G].
- Boundaries: The method assumes `pos` is in world or local space consistent with the FBM implementation [G].
- Degenerate Input: If `base_density` is negative, the clamping step ensures the output remains non-negative [G].

## Subtopics

### [Volume Cloud Generation Pipeline](8286-volume-cloud-generation-pipeline.md)
Generates a patchy, volumetric density field for cloud simulation by applying procedural noise functions with domain warping and edge constraints. It distinguishes itself by incorporating multi-scale domain warping, specific boundary envelope functions, and dual-style noise lattices to produce organic, non-repeating cloud structures. Choose it when simulating large-scale atmospheric phenomena with organic, non-repeating cloud structures.

## Operating characteristics
- Time Complexity: Not given in the sources [G].
- Memory Complexity: Not given in the sources [G].
- Measured Performance: Not given in the sources [G].
- Scaling: Not given in the sources [G].
- Strengths: No pre-computation required; highly flexible; produces organic, non-repeating structures [G].
- Limitations: Computationally expensive if evaluated at high resolution without caching; sensitive to parameter tuning [G].
- When to Use: When procedural, infinite-resolution volume data is needed without storing large voxel grids [G].
- When Not to Use: When pre-computed, static volume data is available and memory bandwidth is a bottleneck [G].

## Background
Origin: Not given in the sources [G].
History and development: Not given in the sources [G].
Usage: The method is part of a broader family of procedural noise applications in computer graphics for generating natural phenomena like clouds, smoke, and terrain [G].

## Sources
[S1] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
