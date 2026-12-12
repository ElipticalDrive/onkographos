# 2D Octaved Noise with Memoization

Also called: Multi-octave noise, Octave Noise, Fractal Noise with Caching

## Overview
2D Octaved Noise with Memoization generates complex, self-similar noise patterns by summing multiple weighted layers (octaves) of a base 2D noise function, where each layer has frequency content limited to a specific range [S1]. It solves the problem of computationally expensive procedural texture generation by caching previously computed noise values for specific coordinate-octave combinations to avoid redundant calculations [S3, unofficial]. Unlike standard octave noise which recomputes base noise for every sample, this method uses a cache to store and retrieve results, improving performance for repeated queries [S3, unofficial].

## How it works
**Inputs:**
- Base coordinates $(x, y)$ in 2D space [S4, unofficial].
- Number of octaves $n_{octaves}$ [S4, unofficial].
- Scale $S$ (spatial frequency divisor) [S4, unofficial].
- Persistence $p$ (amplitude decay factor) [S4, unofficial].
- Lacunarity $L$ (frequency multiplication factor) [S4, unofficial].
- Cache data structure mapping keys to noise values [S3, unofficial].

**Outputs:**
- A single scalar noise value normalized to a consistent range, typically $[0, 1]$ after post-processing [S4, unofficial].

**Data Structures:**
- **Cache:** A hash map or dictionary mapping a composite key to a floating-point value. The key format is a string combining coordinates and octave count, e.g., `f"{x},{y},{n_octaves}"` [S3, unofficial].
- **Noise Grid (for grid-based variants):** A 1D array (e.g., `std::vector<float>`) accessed via helper functions that map 2D coordinates $(x, y)$ to a 1D index using $index = x \cdot width + y$ [S2, unofficial].

**Parameters:**
- $S$ (Scale): Controls the spatial frequency of the base noise. Default: $0.0001$. Must be strictly greater than $0$ [S4, unofficial].
- $p$ (Persistence): Amplitude decay factor per octave. Default: $0.5$ [S4, unofficial].
- $L$ (Lacunarity): Frequency multiplication factor per octave. Default: $2.0$ [S4, unofficial].
- $w_i$ (Weights): Control the contribution of each band to the final result. Perlin initially used $1/2^i$, but typical tools expose them directly to the user [S1].

**Algorithm Steps:**

1.  **Key Generation:** Create a unique cache key for the current request using the input coordinates and octave count: `key = f"{x},{y},{n_octaves}"` [S3, unofficial].
2.  **Cache Check:** Look up `key` in the cache. If found, return the cached value immediately [S3, unofficial].
3.  **Initialization:** Set `result = 0.0`, `total_amplitude = 0.0`, `current_amplitude = 1.0`, and `current_frequency = 1.0` [S4, unofficial].
4.  **Octave Loop:** Iterate $o$ from $0$ to $n_{octaves} - 1$:
    a.  **Coordinate Scaling:** Calculate scaled coordinates for the current octave: $sx = (x / S) \cdot current\_frequency$ and $sy = (y / S) \cdot current\_frequency$ [S4, unofficial].
    b.  **Base Noise Evaluation:** Compute the base noise value $N_o$ at $(sx, sy)$. For grid-based implementations, determine the grid period $P = 2^o$ and frequency $f = 1.0/P$, identify the four surrounding grid points using modulo arithmetic with the grid dimensions, and perform bilinear interpolation: first horizontally between top-left and top-right, then between bottom-left and bottom-right, then vertically between the two horizontal results [S2, unofficial].
    c.  **Accumulation:** Add the weighted noise to the result: $result += N_o \cdot current\_amplitude$. Add the current amplitude to the total: $total\_amplitude += current\_amplitude$ [S4, unofficial].
    d.  **Update for Next Octave:** Update amplitude: $current\_amplitude = current\_amplitude \cdot p$. Update frequency: $current\_frequency = current\_frequency \cdot L$ [S4, unofficial].
5.  **Normalization:** Normalize the result by the total accumulated amplitude: $ans = result / total\_amplitude$ [S3, unofficial]. Some implementations apply additional rescaling to $[0, 1]$ using linear interpolation [S4, unofficial].
6.  **Cache Storage:** Store `ans` in the cache under `key` [S3, unofficial].
7.  **Return:** Return `ans` [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_octaved_noise(x, y, n_octaves, scale, persistence, lacunarity, cache, grid, width, height):
    """
    Generates 2D octaved noise with memoization.
    
    Args:
        x, y: Input coordinates.
        n_octaves: Number of octaves to sum.
        scale: Spatial scale factor.
        persistence: Amplitude decay factor.
        lacunarity: Frequency multiplication factor.
        cache: Dictionary mapping keys to noise values.
        grid: 1D array of random values for the noise grid.
        width, height: Dimensions of the noise grid.
        
    Returns:
        Normalized noise value.
    """
    # 1. Key Generation
    key = f"{x},{y},{n_octaves}"
    
    # 2. Cache Check
    if key in cache:
        return cache[key]
    
    # 3. Initialization
    result = 0.0
    total_amplitude = 0.0
    current_amplitude = 1.0
    current_frequency = 1.0
    
    # 4. Octave Loop
    for o in range(n_octaves):
        # a. Coordinate Scaling
        sx = (x / scale) * current_frequency
        sy = (y / scale) * current_frequency
        
        # b. Base Noise Evaluation (Grid-based bilinear interpolation)
        gx = int(sx)
        gy = int(sy)
        fx = sx - gx
        fy = sy - gy
        
        # Wrap grid coordinates
        x0 = gx % width
        y0 = gy % height
        x1 = (x0 + 1) % width
        y1 = (y0 + 1) % height
        
        # Map 2D grid indices to 1D array (row-major: x * height + y)
        v00 = grid[x0 * height + y0]
        v10 = grid[x1 * height + y0]
        v01 = grid[x0 * height + y1]
        v11 = grid[x1 * height + y1]
        
        # Bilinear interpolation
        top = v00 + (v10 - v00) * fx
        bottom = v01 + (v11 - v01) * fx
        noise_value = top + (bottom - top) * fy
        
        # c. Accumulation
        result += noise_value * current_amplitude
        total_amplitude += current_amplitude
        
        # d. Update for Next Octave
        current_amplitude *= persistence
        current_frequency *= lacunarity
        
    # 5. Normalization
    if total_amplitude == 0:
        ans = 0.0
    else:
        ans = result / total_amplitude
        
    # 6. Cache Storage
    cache[key] = ans
    
    # 7. Return
    return ans
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** Scale must be strictly greater than zero; otherwise, division by zero occurs during coordinate scaling [S4, unofficial].
- **Negative Weights:** Negative weights cannot cancel energy from a frequency band because noise has random phase. To produce a spectrum with no energy at some frequencies, the primitive noise function must be band-pass rather than merely band-limited [S1].

## Subtopics

### Normalized Octave Noise
Scales the octave noise result by the maximum possible amplitude to ensure the output range is consistent regardless of the number of octaves or persistence value [S5, unofficial]. The exact formula for the maximum amplitude helper is not given in the sources [S5, unofficial]. This variant is useful when a fixed output range is required independent of the fractal dimension settings [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(n_{octaves})$ per unique coordinate query. With memoization, repeated queries for the same coordinates are $O(1)$ [G].
- **Memory Complexity:** $O(N)$ where $N$ is the number of unique cached coordinate-octave combinations [G].
- **Performance:** Significantly faster than non-cached octave noise for static scenes or repeated sampling of the same regions [G]. Performance degrades if the cache misses frequently due to high variability in input coordinates [G].
- **Strengths:** Consistent output range (with normalization), efficient for repeated queries, smooth transitions between octaves [G].
- **Limitations:** High memory usage for large caches, potential cache thrashing in dynamic scenes [G].
- **When to Use:** Static terrain generation, procedural texture baking, scenes where noise values are sampled repeatedly [G].
- **When Not to Use:** Highly dynamic scenes with unique coordinates every frame, memory-constrained environments [G].

## Background
The concept of summing octaves of noise was introduced by Ken Perlin in 1985 [S1]. Goldberg et al. used weighted octave noise to cancel mapping distortions and dynamically adapt noise to viewing conditions [S1].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] nnarain/VoxelEngine, https://github.com/nnarain/VoxelEngine, fetched 2026-10-27 (unofficial)
[S3] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
[S4] dsunshi/tellus, https://github.com/dsunshi/tellus, fetched 2026-10-27 (unofficial)
[S5] GitHub Repo for VoxelEngine, https://github.com/TheSlabby/VoxelEngine, fetched 2026-10-29 (unofficial)
