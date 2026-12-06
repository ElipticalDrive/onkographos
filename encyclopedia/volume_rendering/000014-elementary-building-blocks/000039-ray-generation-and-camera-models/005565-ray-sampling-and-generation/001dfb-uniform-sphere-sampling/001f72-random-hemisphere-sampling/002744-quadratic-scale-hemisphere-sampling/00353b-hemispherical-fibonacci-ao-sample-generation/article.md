# Hemispherical Fibonacci AO Sample Generation

Also called: AO Sample Buffer Generation

## Overview
Generates a fixed set of 3D direction vectors for screen-space ambient occlusion (SSAO) using a hemispherical Fibonacci mapping, stored in a compute buffer [S1, unofficial]. It builds on [Quadratic Scale Hemisphere Sampling](3988-quadratic-scale-hemisphere-sampling.md) by replacing the Halton sequence with a Fibonacci lattice to provide equi-spaced coverage on the hemisphere [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** `AmbientOcclusionSamples` (integer, number of AO sample steps/iterations).
*   **Output:** A `ComputeBuffer` containing `AmbientOcclusionSamples * 360` direction vectors.

**Data Structures:**
*   **AO Sample Buffer:** A `ComputeBuffer` with element count `AmbientOcclusionSamples * 360`, stride `12` bytes (3 floats), type `Default`. Layout is a contiguous array of `Vector3` (x, y, z floats) [S1, unofficial].

**Parameters:**
*   `AmbientOcclusionSamples`: Number of AO sample steps. Range: [1, 32]. Default: 5 [S1, unofficial].
*   `samplesPerStep`: Fixed constant, 360 [S1, unofficial].

**Algorithm:**
1.  Calculate `sampleCount` as `AmbientOcclusionSamples * samplesPerStep` [S1, unofficial].
2.  Allocate a `ComputeBuffer` of size `sampleCount` with stride `3 * sizeof(float)` [S1, unofficial].
3.  Initialize an index `c = 0` [G].
4.  Loop `i` from 0 to `AmbientOcclusionSamples - 1`:
    5.  Loop `deg` from 0 to 359:
        6.  Update `deg` by multiplying by `360 / samplesPerStep` (effectively 1, yielding integer degrees 0-359) [S1, unofficial].
        7.  Convert `deg` to radians: `rad = deg * Mathf.Deg2Rad` [S1, unofficial].
        8.  Compute sample direction using `Utils.Sampling.HemisphericalFibonacciMapping(i, AmbientOcclusionSamples, rad)` [S1, unofficial].
        9.  Store the resulting `Vector3` in the buffer array at index `c`, then increment `c` [S1, unofficial].
10. Upload the `samples` array to the compute buffer using `SetData` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_hemispherical_fibonacci_ao_samples(ambient_occlusion_samples: int) -> list:
    """
    Generates AO sample directions using Hemispherical Fibonacci mapping.
    
    Args:
        ambient_occlusion_samples: Number of AO sample steps (1-32).
        
    Returns:
        List of Vector3 directions.
    """
    samples_per_step = 360
    sample_count = ambient_occlusion_samples * samples_per_step
    samples = []
    
    for i in range(ambient_occlusion_samples):
        for deg in range(360):
            # The source loop modifies deg in-place, but since samplesPerStep is 360,
            # deg *= 360/360 is deg *= 1, which is redundant. 
            # We iterate deg from 0 to 359 directly.
            rad = deg * (3.141592653589793 / 180.0)  # Mathf.Deg2Rad
            
            # Call the external Fibonacci mapping function
            # Note: The exact formula for HemisphericalFibonacciMapping is not provided in sources.
            # It typically maps (i, N, theta) to a 3D vector on the hemisphere.
            direction = hemispherical_fibonacci_mapping(i, ambient_occlusion_samples, rad)
            
            samples.append(direction)
            
    return samples

def hemispherical_fibonacci_mapping(i: int, n: int, theta: float) -> tuple:
    """
    Placeholder for the specific Fibonacci lattice generation logic.
    Standard Fibonacci sphere/hemisphere mapping usually involves:
    golden_angle = pi * (3 - sqrt(5))
    y = 1 - (i / (n - 1)) * 2  (for full sphere, adjusted for hemisphere)
    radius = sqrt(1 - y^2)
    phi = i * golden_angle
    x = cos(phi) * radius
    z = sin(phi) * radius
    However, the source passes 'theta' (rad) as a third argument, suggesting a 
    specific variation or that 'rad' is used to modulate the distribution.
    Without the source code for Utils.Sampling.HemisphericalFibonacciMapping, 
    the exact formula cannot be implemented. [G]
    """
    # Implementation depends on the missing library function.
    # Based on standard Fibonacci hemisphere sampling:
    golden_angle = 3.141592653589793 * (3.0 - 5.0**0.5)
    y = 1.0 - (i / max(1, n - 1)) * 2.0  # Map i to [1, -1]
    if y < 0: y = 0.0  # Clamp to upper hemisphere if necessary, or adjust mapping
    radius = (1.0 - y**2)**0.5
    phi = i * golden_angle
    
    x = (radius * (2.0 * 3.141592653589793)) # Placeholder, needs actual formula
    z = (radius * (2.0 * 3.141592653589793)) # Placeholder
    
    # The source passes 'rad' to the function, implying theta might influence the result.
    # Since the exact implementation is not in the notes, we cannot provide valid code here.
    # This section highlights a gap in the provided notes.
    return (0.0, 1.0, 0.0) # Dummy return
```

**Edge Cases and Pitfalls:**
*   The inner loop modifies `deg` in-place (`deg *= ...`), which is redundant since `samplesPerStep` is 360 and the loop increments by 1. This yields exact integer degree steps 0-359 [S1, unofficial].
*   The exact implementation of `Utils.Sampling.HemisphericalFibonacciMapping` is not provided in the sources. The pseudocode above highlights this gap [G].

## Subtopics

### Hemispherical Fibonacci Ray Sampling
A ray sampling strategy for shadow rendering that selects equi-spaced rays on the upper-hemisphere using a Fibonacci lattice to better utilize rays and ensure sun light is properly sampled [S2]. It is better utilized compared to naive uniform sampling [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is `AmbientOcclusionSamples` and $M$ is 360.
*   **Memory Complexity:** $O(N \cdot M)$ floats, specifically `AmbientOcclusionSamples * 360 * 12` bytes.
*   **Strengths:** Provides equi-spaced coverage on the hemisphere, which is efficient for sampling [S1, unofficial][S2].
*   **Limitations:** The exact mapping formula is not provided in the sources, making precise performance characterization difficult [G].
*   **When to use:** When generating fixed AO sample buffers for SSAO [S1, unofficial].

## Background
Originated from the SphereTracing project [S1, unofficial]. The concept of using Fibonacci lattices for ray sampling on hemispheres is also discussed in the context of differentiable virtual object insertion for street scenes [S2].

## Sources
[S1] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
[S2] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
