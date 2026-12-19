# Chunk Noise Generation

Also called: NoiseJob

## Overview
Chunk Noise Generation is a procedural noise generation method that computes a 3D density field using layered Perlin noise with surface constraints, executed in parallel jobs [S1, unofficial]. It differs from standard gradient-based noise by incorporating a 2D surface noise check to constrain the 3D volume generation to specific height-based regions, effectively creating terrain-like or cloud-like density masks [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A `NoiseJob` struct containing parameters for noise generation, including `surfaceLevel` (float), `offset` (float3), `seed` (float3), `ampl` (float), `freq` (float), `oct` (int), and `size` (int) [S1, unofficial].
*   **Output**: A `WriteOnly NativeArray<float>` named `noiseMap` containing the computed density values [S1, unofficial].

**Data Structures**
The `NoiseJob` struct layout is defined as follows [S1, unofficial]:
*   `surfaceLevel`: `float`
*   `offset`: `float3`
*   `seed`: `float3`
*   `ampl`: `float`
*   `freq`: `float`
*   `oct`: `int`
*   `noiseMap`: `WriteOnly NativeArray<float>`
*   `size`: `int`

**Algorithm Steps**
The generation process evaluates each voxel position `pos` in parallel [S1, unofficial]. The core logic involves three noise functions: `SurfaceNoise2D`, `PerlinNoise3D`, and `PerlinNoise3DSnake` [S1, unofficial].

1.  **Surface Constraint Check**: Evaluate two 2D noise functions at the horizontal position `(pos.x, pos.z)` [S1, unofficial].
    *   Condition A: `SurfaceNoise2D(pos.x, pos.z) > pos.y + offset.y - surfaceLevel` [S1, unofficial].
    *   Condition B: `SurfaceNoise2D(pos.x + seed.x, pos.z + seed.z) > -pos.y - offset.y - surfaceLevel` [S1, unofficial].
    *   If both conditions are true, initialize `value = 1.0f - PerlinNoise3D(pos)` [S1, unofficial].
    *   If the resulting `value < 1.0f`, add `PerlinNoise3DSnake(pos)` to `value` [S1, unofficial].
    *   Finally, negate `value` to produce the final density [S1, unofficial].
    *   If conditions are not met, the density remains 0 [S1, unofficial].

2.  **PerlinNoise3D Evaluation**:
    *   Initialize `total = 0` [S1, unofficial].
    *   Loop `i` from 0 to `oct - 1`:
        *   Calculate scaled coordinates:
            $$ x' = (x + offset.x + seed.x) \times freq $$
            $$ y' = (y + offset.y + seed.y) \times freq $$
            $$ z' = (z + offset.z + seed.z) \times freq $$
        *   Add the noise contribution:
            $$ total \leftarrow total + gradient\_noise\_3d(x', y', z') \times ampl $$
        *   Update parameters for the next octave:
            $$ ampl \leftarrow ampl \times 2 $$
            $$ freq \leftarrow freq \times 0.5 $$
    *   After the loop, subtract the modulo:
        $$ total \leftarrow total - (total \pmod{2.5}) $$
    *   Return `total` [S1, unofficial].

3.  **PerlinNoise3DSnake Evaluation**:
    *   Identical to `PerlinNoise3D`, but the initial `freq` is set to `this.freq + 0.03f` [S1, unofficial].

4.  **SurfaceNoise2D Evaluation**:
    *   Initialize `total = 0` [S1, unofficial].
    *   Loop `i` from 0 to `oct - 1`:
        *   Calculate scaled coordinates:
            $$ x' = (x + offset.x + seed.x) \times freq $$
            $$ z' = (z + offset.z + seed.z) \times freq $$
        *   Add the noise contribution:
            $$ total \leftarrow total + gradient\_noise\_2d(x', z') \times ampl $$
        *   Update parameters for the next octave:
            $$ ampl \leftarrow ampl \times 2 $$
            $$ freq \leftarrow freq \times 0.5 $$
    *   After the loop, return `total % 5.0` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gradient_noise_3d(x, y, z):
    """Standard gradient noise evaluation based on shared principles [G]."""
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    def fade(t): return 6*t**5 - 15*t**4 + 10*t**3
    ux, uy, uz = fade(fx), fade(fy), fade(fz)
    def hash(i, j, k): return (i * 1297 + j * 3571 + k * 73) % 12
    grads = [
        (1,1,0), (-1,1,0), (1,-1,0), (-1,-1,0),
        (1,0,1), (-1,0,1), (1,0,-1), (-1,0,-1),
        (0,1,1), (0,-1,1), (0,1,-1), (0,-1,-1)
    ]
    def dot(g, dx, dy, dz): return g[0]*dx + g[1]*dy + g[2]*dz
    g000 = grads[hash(ix, iy, iz)]
    g100 = grads[hash(ix+1, iy, iz)]
    g010 = grads[hash(ix, iy+1, iz)]
    g110 = grads[hash(ix+1, iy+1, iz)]
    g001 = grads[hash(ix, iy, iz+1)]
    g101 = grads[hash(ix+1, iy, iz+1)]
    g011 = grads[hash(ix, iy+1, iz+1)]
    g111 = grads[hash(ix+1, iy+1, iz+1)]
    n000 = dot(g000, fx, fy, fz)
    n100 = dot(g100, fx-1, fy, fz)
    n010 = dot(g010, fx, fy-1, fz)
    n110 = dot(g110, fx-1, fy-1, fz)
    n001 = dot(g001, fx, fy, fz-1)
    n101 = dot(g101, fx-1, fy, fz-1)
    n011 = dot(g011, fx, fy-1, fz-1)
    n111 = dot(g111, fx-1, fy-1, fz-1)
    def lerp(a, b, t): return a + t*(b-a)
    x1 = lerp(n000, n100, ux)
    x2 = lerp(n010, n110, ux)
    y1 = lerp(n001, n101, ux)
    y2 = lerp(n011, n111, ux)
    x3 = lerp(x1, x2, uy)
    y3 = lerp(y1, y2, uy)
    return lerp(x3, y3, uz)

def gradient_noise_2d(x, z):
    """2D variant of gradient_noise_3d [G]."""
    ix, iz = math.floor(x), math.floor(z)
    fx, fz = x - ix, z - iz
    def fade(t): return 6*t**5 - 15*t**4 + 10*t**3
    ux, uz = fade(fx), fade(fz)
    def hash(i, k): return (i * 1297 + k * 73) % 12
    grads = [(1,1), (-1,1), (1,-1), (-1,-1), (1,0), (-1,0), (0,1), (0,-1)]
    def dot(g, dx, dz): return g[0]*dx + g[1]*dz
    g00 = grads[hash(ix, iz)]
    g10 = grads[hash(ix+1, iz)]
    g01 = grads[hash(ix, iz+1)]
    g11 = grads[hash(ix+1, iz+1)]
    n00 = dot(g00, fx, fz)
    n10 = dot(g10, fx-1, fz)
    n01 = dot(g01, fx, fz-1)
    n11 = dot(g11, fx-1, fz-1)
    def lerp(a, b, t): return a + t*(b-a)
    x1 = lerp(n00, n10, ux)
    x2 = lerp(n01, n11, ux)
    return lerp(x1, x2, uz)

def surface_noise_2d(x, z, offset, seed, ampl, freq, oct):
    total = 0.0
    for i in range(oct):
        x_scaled = (x + offset.x + seed.x) * freq
        z_scaled = (z + offset.z + seed.z) * freq
        total += gradient_noise_2d(x_scaled, z_scaled) * ampl
        ampl *= 2.0
        freq *= 0.5
    return total % 5.0

def perlin_noise_3d(x, y, z, offset, seed, ampl, freq, oct):
    total = 0.0
    for i in range(oct):
        x_scaled = (x + offset.x + seed.x) * freq
        y_scaled = (y + offset.y + seed.y) * freq
        z_scaled = (z + offset.z + seed.z) * freq
        total += gradient_noise_3d(x_scaled, y_scaled, z_scaled) * ampl
        ampl *= 2.0
        freq *= 0.5
    return total - (total % 2.5)

def perlin_noise_3d_snake(x, y, z, offset, seed, ampl, freq, oct):
    return perlin_noise_3d(x, y, z, offset, seed, ampl, freq + 0.03, oct)

def chunk_noise_generate(pos, job):
    value = 0.0
    s1 = surface_noise_2d(pos.x, pos.z, job.offset, job.seed, job.ampl, job.freq, job.oct)
    s2 = surface_noise_2d(pos.x + job.seed.x, pos.z + job.seed.z, job.offset, job.seed, job.ampl, job.freq, job.oct)
    threshold1 = pos.y + job.offset.y - job.surfaceLevel
    threshold2 = -pos.y - job.offset.y - job.surfaceLevel
    if s1 > threshold1 and s2 > threshold2:
        value = 1.0 - perlin_noise_3d(pos.x, pos.y, pos.z, job.offset, job.seed, job.ampl, job.freq, job.oct)
        if value < 1.0:
            value += perlin_noise_3d_snake(pos.x, pos.y, pos.z, job.offset, job.seed, job.ampl, job.freq, job.oct)
    return -value
```

**Parameters**
*   `oct`: Number of octaves for noise fractal summation. Typical value not specified in sources [S1, unofficial].
*   `ampl`: Amplitude multiplier for noise. Doubles each octave [S1, unofficial].
*   `freq`: Frequency multiplier for noise. Halves each octave [S1, unofficial].

**Edge Cases and Pitfalls**
*   The modulo operations (`% 2.5` and `% 5`) are non-standard for noise functions and may introduce discontinuities or unexpected value ranges if not handled carefully [S1, unofficial].
*   The surface constraint logic relies on specific comparisons between 2D noise and the Y-coordinate, which may require tuning `surfaceLevel` and `offset` for desired density shapes [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of voxels $N$ and the number of octaves $O$. Each voxel requires $O(O)$ noise evaluations [S1, unofficial].
*   **Memory Complexity**: $O(N)$ for the output `noiseMap` [S1, unofficial].
*   **Performance**: Executed in parallel jobs, suitable for GPU or multi-threaded CPU execution [S1, unofficial].
*   **Strengths**: Efficiently generates constrained 3D noise fields suitable for terrain or cloud masking [S1, unofficial].
*   **Limitations**: The specific modulo operations and surface constraint logic are non-standard and may not generalize to other noise applications without modification [S1, unofficial].

## Background
Chunk Noise Generation is an implementation for procedural terrain generation in Unity [S1, unofficial]. It is designed to work with marching cubes algorithms to extract meshes from voxel data [S1, unofficial].

## Sources
[S1] Fobri/Fast-Unity-Marching-Cubes, https://github.com/Fobri/Fast-Unity-Marching-Cubes, fetched 2026-10-26 (unofficial)
