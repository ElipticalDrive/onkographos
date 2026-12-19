# Spherical Ambient Occlusion

Also called: Hemisphere AO, Spherical Sampling AO

## Overview
Spherical Ambient Occlusion estimates ambient occlusion by sampling the Signed Distance Field (SDF) at points distributed on a sphere around a surface point, then combining these samples to compute an occlusion factor [S1, unofficial]. It differs from its parent, [Ambient Occlusion via SDF](1631-ambient-occlusion-via-sdf.md), which compares the SDF value along a single normal direction against an unoccluded expectation, by using a multi-directional spherical probe to capture occlusion from all sides [S1, unofficial].

## How it works
**Inputs:**
- `hitPos`: The 3D position on the surface where shading is computed.
- `_aoSamples`: Number of spherical samples (integer).
- `_aoKernelSize`: Radius of the AO sampling sphere (float).

**Outputs:**
- `ao`: The final ambient occlusion factor in the range [0, 1], where 0 is fully occluded (dark) and 1 is fully open (bright) [S1, unofficial].

**Data Structures:**
- No complex data structures are required. The method operates on scalar values and simple 3D vectors [G].

**Parameters:**
- `_aoSamples`: Number of samples. Typical value: 8. Range: 0–32 [S1, unofficial].
- `_aoKernelSize`: Sampling radius. Typical value: 0.075. Range: 0.0–0.25 [S1, unofficial].

**Algorithm:**
The method generates sample points on a unit sphere using a golden-ratio-based spiral distribution to ensure uniform density and avoid clustering at the poles [S1, unofficial]. It scales these points by `_aoKernelSize`, samples the SDF, and aggregates the results [S1, unofficial].

1. Initialize `ao = 0.0`.
2. Define constants:
   - $\phi = \pi (3 - \sqrt{5})$ [S1, unofficial].
   - $N = \text{_aoSamples}$ [S1, unofficial].
3. Loop $i$ from $0$ to $N - 1$:
   a. Calculate spherical coordinates for the $i$-th sample:
      - $p_y = 1 - \frac{i}{N} \cdot 2$ [S1, unofficial].
      - $r = \sqrt{1 - p_y^2}$ [S1, unofficial].
      - $\theta = \phi \cdot i$ [S1, unofficial].
      - $p_x = \cos(\theta) \cdot r$ [S1, unofficial].
      - $p_z = \sin(\theta) \cdot r$ [S1, unofficial].
   b. Construct the sample direction vector $\mathbf{p} = (p_x, p_y, p_z)$ [S1, unofficial].
   c. Calculate the sample position: $\mathbf{samplePos} = \text{hitPos} + \mathbf{p} \cdot \text{_aoKernelSize}$ [S1, unofficial].
   d. Sample the SDF: $d = \text{SDF}(\mathbf{samplePos})$ [S1, unofficial].
   e. Accumulate the occlusion contribution:
      - $s = \text{saturate}(d / \text{_aoKernelSize})$ [S1, unofficial].
      - $\text{ao} += s$ [S1, unofficial].
4. Normalize the accumulated value:
   - $\text{ao} = \text{ao} / (N \cdot 0.5)$ [S1, unofficial].
5. Apply a non-linear transfer function to enhance contrast:
   - $\text{ao} = 1.0 - (1.0 - \text{ao})^2$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def spherical_ambient_occlusion(hit_pos, ao_samples, ao_kernel_size):
    if ao_samples == 0:
        return 1.0

    phi = math.pi * (3.0 - math.sqrt(5.0))
    ao_acc = 0.0

    for i in range(ao_samples):
        # Calculate spherical coordinates
        py = 1.0 - (i / ao_samples) * 2.0
        r = math.sqrt(1.0 - py * py)
        theta = phi * i
        px = math.cos(theta) * r
        pz = math.sin(theta) * r

        # Construct sample vector in local space
        sample_dir = (px, py, pz)

        # Sample position
        sample_pos = (hit_pos[0] + sample_dir[0] * ao_kernel_size,
                      hit_pos[1] + sample_dir[1] * ao_kernel_size,
                      hit_pos[2] + sample_dir[2] * ao_kernel_size)

        # Sample SDF at sample_pos [G]
        sdf_val = 0.0  # Implementation depends on SDF storage [G]

        # Accumulate
        s = max(0.0, min(1.0, sdf_val / ao_kernel_size))
        ao_acc += s

    # Normalize
    ao = ao_acc / (ao_samples * 0.5)

    # Non-linear transfer
    ao = 1.0 - (1.0 - ao) ** 2.0

    return ao
```

**Edge Cases and Pitfalls:**
- **Zero Samples:** If `_aoSamples` is 0, the loop does not run, and the result should be 1.0 (fully open) to avoid division by zero or undefined behavior [G].
- **Precision:** The calculation of $r = \sqrt{1 - p_y^2}$ can suffer from precision issues if $p_y$ is very close to $\pm 1$ [G].
- **Boundary Conditions:** If the sampling sphere extends outside the valid SDF domain, the SDF sampling function must handle out-of-bounds queries gracefully (e.g., by returning a large positive value or clamping) [G].
- **Normal Alignment:** The sample distribution assumes the Y-axis of the local coordinate system aligns with the surface normal. Incorrect basis construction will lead to incorrect occlusion estimates [G].

## Subtopics

### Isosurface Ambient Occlusion
A shading technique that probes nearby directions to darken points enclosed by material, providing 3-D depth cues for crevices and folds [S2, unofficial]. It probes 12 nearby directions at each isosurface point and darkens points based on the probe results [S2, unofficial]. The parameter `ao_radius` specifies the radius in cells for probing nearby directions [S2, unofficial]. A key characteristic is that the AO effect only darkens points; it does not brighten them, and the output values stay within [0, 1] [S2, unofficial].

## Operating characteristics
**Time Complexity:** Not given in the sources. [G]
**Memory Complexity:** Not given in the sources. [G]
**Performance:** Not given in the sources. [G]
**Scaling:** Not given in the sources. [G]
**Strengths:** Not given in the sources. [G]
**Limitations:** Not given in the sources. [G]
**When to Use:** Not given in the sources. [G]
**When Not to Use:** Not given in the sources. [G]

## Background
Not given in the sources. [G]

## Sources
[S1] samuelbigos/signed_distance_fields_in_unity, https://github.com/samuelbigos/signed_distance_fields_in_unity, fetched 2026-10-27 (unofficial)
[S2] feat(immersive): pre-integrated transfer function (single-field render_scene), https://github.com/ManuelBehrendt/Mera.jl/pull/269, fetched 2026-10-27 (unofficial)
