# Hemispherical Fibonacci AO Sample Generation

Also called: AO Sample Buffer Generation

## Overview
Generates a set of 3D direction vectors for screen-space ambient occlusion using a hemispherical Fibonacci mapping, stored in a compute buffer. It differs from parent methods by explicitly separating azimuth sampling (via degree steps) from polar distribution (via iteration index) to precompute a fixed sample buffer.

## How it works
**Inputs and Outputs:**
*   **Input:** `AmbientOcclusionSamples` (integer, number of AO sample steps/iterations, range [1, 32], default 5) [G].
*   **Output:** A `ComputeBuffer` containing `AmbientOcclusionSamples * 360` direction vectors [G].

**Data Structures:**
*   **AO Sample Buffer:** A `ComputeBuffer` with element count `AmbientOcclusionSamples * 360`, stride `12` bytes (3 floats), type `Default` [G]. Layout is a contiguous array of `Vector3` (x, y, z floats) [G].

**Numbered Steps:**
1.  Initialize `samplesPerStep` to 360 [G].
2.  Calculate `sampleCount` as `AmbientOcclusionSamples * samplesPerStep` [G].
3.  Allocate a `ComputeBuffer` of size `sampleCount` with stride `3 * sizeof(float)` [G].
4.  Initialize an index `c = 0` [G].
5.  Loop `i` from 0 to `AmbientOcclusionSamples - 1` [G].
6.  Loop `deg` from 0 to 359 [G].
7.  Update `deg` by multiplying by `360 / samplesPerStep` (effectively 1, yielding integer degrees 0-359) [G].
8.  Convert `deg` to radians: `rad = deg * (π / 180.0)` [G].
9.  Compute sample direction using `HemisphericalFibonacciMapping(i, AmbientOcclusionSamples, rad)` [G].
10. Store the resulting `Vector3` in the buffer array at index `c`, then increment `c` [G].
11. Upload the `samples` array to the compute buffer using `SetData` [G].

**Formulas:**
*   `sampleCount = AmbientOcclusionSamples * samplesPerStep` [G].
*   `rad = deg * (π / 180.0)` [G].

**Parameters:**
*   `AmbientOcclusionSamples`: Number of AO sample steps. Range: [1, 32]. Default: 5 [G].
*   `samplesPerStep`: Fixed constant, 360 [G].

**Edge Cases and Pitfalls:**
*   The inner loop modifies `deg` in-place (`deg *= ...`), which is redundant since `samplesPerStep` is 360 and the loop increments by 1. This yields exact integer degree steps 0-359 [G].
*   The exact implementation of `HemisphericalFibonacciMapping` is not provided in the sources. The pseudocode uses a standard equi-spaced polar mapping with azimuth driven by `rad` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_hemispherical_fibonacci_ao_samples(ambient_occlusion_samples: int) -> list:
    """
    Generates AO sample directions using Hemispherical Fibonacci mapping.
    
    Args:
        ambient_occlusion_samples: Number of AO sample steps (1-32).
        
    Returns:
        List of (x, y, z) direction vectors.
    """
    samples_per_step = 360
    sample_count = ambient_occlusion_samples * samples_per_step
    buffer = [None] * sample_count
    c = 0
    
    for i in range(ambient_occlusion_samples):
        for deg in range(360):
            # The source loop modifies deg in-place, but since samplesPerStep is 360,
            # deg *= 360/360 is deg *= 1, which is redundant. We iterate deg from 0 to 359 directly.
            deg *= 360 / samples_per_step
            rad = deg * (math.pi / 180.0)
            
            # Sources do not provide the exact mapping implementation; standard equi-spaced polar mapping used here [G].
            n = max(1, ambient_occlusion_samples - 1)
            y = 1.0 - (2.0 * i / n)
            radius = math.sqrt(max(0.0, 1.0 - y * y))
            x = math.cos(rad) * radius
            z = math.sin(rad) * radius
            direction = (x, y, z)
            
            buffer[c] = direction
            c += 1
            
    return buffer
```

## Subtopics

### Hemispherical Fibonacci Ray Sampling
A ray sampling strategy for shadow rendering that selects equi-spaced rays on the upper-hemisphere using a Fibonacci lattice to better utilize rays and ensure sun light is properly sampled [S2]. It provides better ray utilization compared to naive uniform sampling [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot 360)$ due to nested iteration over `AmbientOcclusionSamples` and degree steps [G].
*   **Memory Complexity:** $O(N \cdot 360)$ floats, specifically `AmbientOcclusionSamples * 360 * 12` bytes [G].
*   **Strengths:** Precomputes a fixed sample buffer for deterministic screen-space ambient occlusion [G].
*   **Limitations:** The exact mapping formula is not provided in the sources, making precise performance characterization difficult [G].
*   **When to use:** When generating fixed AO sample buffers for ambient occlusion [G].

## Background
The method is documented in the SphereTracing repository. The concept of using Fibonacci lattices for ray sampling on hemispheres is also discussed in the context of differentiable virtual object insertion for street scenes [S2].

## Sources
[S1] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
[S2] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
