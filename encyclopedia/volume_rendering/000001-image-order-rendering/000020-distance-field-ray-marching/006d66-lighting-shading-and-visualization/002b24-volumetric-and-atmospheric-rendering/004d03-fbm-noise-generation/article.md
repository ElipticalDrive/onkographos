# fBm Noise Generation

Also called: Water Vapour Emulation (fBm Noise Generation), fBm Noise Generation for Cloud Density, fBm density simulation, fractal Brownian motion noise, uniform noise cube

## Overview
A technique to simulate the irregular density of water droplets in clouds by generating fractal Brownian motion (fBm) noise from a pre-computed 3D noise cube [S1]. It transforms uniform random noise into a Gaussian-like distribution suitable for atmospheric vapour simulation, distinct from procedural Perlin noise implementations by relying on a static lookup texture [S1].

## How it works
**Inputs and Outputs**
*   **Input**: A 3D texture (noise cube) containing pre-computed uniform random noise values [S1].
*   **Output**: A scalar density value for a given 3D coordinate $\mathbf{x}$, representing cloud density [S1].

**Data Structures**
*   **Noise Cube**: A 3D array of dimensions $64 \times 64 \times 64$ storing single-precision floating-point values representing uniform random noise [S1]. This cube is pre-calculated on the host CPU and transferred to GPU memory [S1].

**Parameters**
*   $w$: Octave scale factor (amplitude decay). The source specifies $w < 1$ [S1].
*   $s$: Noise sampling factor (frequency increase). The source specifies $s > 1$ [S1].
*   $n$: Number of octaves. The source specifies $n = 5$ [S1]. Increasing octaves above 5 does not improve vapour deformation shape and decreases frame performance [S1].

**Formula**
The fBm noise is calculated as a fractal sum:
$$ fBm(\mathbf{x}) = \sum_{i=0}^{n-1} w^i \cdot Noise(s^i \cdot \mathbf{x}) $$
where $Noise(\cdot)$ samples the uniform noise cube [S1].

**Steps**
1.  **Pre-computation**: Generate a $64 \times 64 \times 64$ 3D array filled with uniform random noise values on the host CPU [S1].
2.  **Transfer**: Upload the 3D noise cube to GPU memory [S1].
3.  **Sampling**: For each ray step in the fragment shader, sample the noise cube at the scaled coordinate $s^i \cdot \mathbf{x}$ for each octave $i$ [S1].
4.  **Accumulation**: Sum the weighted noise values using the fBm formula [S1]. The implementation uses an unrolled summation in the fragment shader to improve performance [S1].
5.  **Density Mapping**: The resulting scalar value is used as the cloud density for the ray marching algorithm [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def generate_noise_cube(size=64):
    """Generates a 3D array of uniform random noise on the host CPU."""
    return [[[random.uniform(0.0, 1.0) for z in range(size)] for y in range(size)] for x in range(size)]

def sample_uniform_noise(cube, p, size=64):
    """Samples the 3D noise cube with clamping [G]."""
    ix = max(0, min(size - 1, int(p[0] * size)))
    iy = max(0, min(size - 1, int(p[1] * size)))
    iz = max(0, min(size - 1, int(p[2] * size)))
    return cube[ix][iy][iz]

def fbm_noise(coord, octaves=5, w=0.5, s=2.0, noise_cube=None):
    """Computes fBm noise using a pre-sampled uniform noise cube [S1]."""
    total = 0.0
    current_coord = coord
    current_weight = 1.0

    # Unrolled loop for 5 octaves as per source optimization [S1]
    # Octave 0
    total += current_weight * sample_uniform_noise(noise_cube, current_coord)
    current_coord = [current_coord[0] * s, current_coord[1] * s, current_coord[2] * s]
    current_weight *= w

    # Octave 1
    total += current_weight * sample_uniform_noise(noise_cube, current_coord)
    current_coord = [current_coord[0] * s, current_coord[1] * s, current_coord[2] * s]
    current_weight *= w

    # Octave 2
    total += current_weight * sample_uniform_noise(noise_cube, current_coord)
    current_coord = [current_coord[0] * s, current_coord[1] * s, current_coord[2] * s]
    current_weight *= w

    # Octave 3
    total += current_weight * sample_uniform_noise(noise_cube, current_coord)
    current_coord = [current_coord[0] * s, current_coord[1] * s, current_coord[2] * s]
    current_weight *= w

    # Octave 4
    total += current_weight * sample_uniform_noise(noise_cube, current_coord)

    return total
```

**Edge Cases and Pitfalls**
*   **Octave Count**: Increasing octaves beyond 5 yields no visual improvement for vapour deformation and reduces performance [S1].
*   **Precision**: The noise cube uses single-precision floats [S1].
*   **Boundary Conditions**: The source does not specify wrapping or clamping behavior for the noise cube sampling [S1]. Implementers must choose a boundary condition [G].

## Operating characteristics
*   **Time Complexity**: $O(n)$ per sample, where $n$ is the number of octaves [G].
*   **Memory Complexity**: $O(N^3)$ for the noise cube, where $N=64$, requiring approximately 1 MB of GPU memory [G].
*   **Performance**: Pre-calculating the noise on the host and transferring it to the GPU achieves higher frames-per-second compared to procedural generation per pixel [S1].
*   **Strengths**: Efficient real-time rendering on GPU hardware; produces a Gaussian-like distribution suitable for cloud density [S1].
*   **Limitations**: Fixed resolution ($64^3$) may limit detail at high zoom levels; increasing octaves degrades performance without visual gain [S1].

## Background
*   **Origin**: The method is described in the context of efficient algorithms for real-time GPU volumetric cloud rendering [S1].
*   **History**: It references Iñigo Quilez’s homepage for the fBm concept [S1]. The specific implementation uses uniform noise instead of Perlin noise, differing from the standard fractal sum of Perlin noise functions often cited [S1].
*   **Usage**: Used in ray-tracing of three-dimensional points in real time, parallelized by GPU shader technology [S1].

## Sources
[S1] Efficient Algorithms for Real-Time GPU Volumetric Cloud Rendering with Enhanced Geometry, https://doi.org/10.3390/sym10040125, fetched 2026-10-26
