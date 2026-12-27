# Hash-based Pseudo-Random Number Generator

Also called: Hash Functions, Hash-based PRNG, Integer to Float Mapping, Pseudo-Random Number Generator (Hash), Random Number Generation for Noise, hash12, hash13

## Overview
A deterministic pseudo-random number generator that maps integer or floating-point coordinates to a uniform random value in $[0, 1)$ using fast arithmetic operations (dot products, sine, and fractional parts) [S1, S2, unofficial][S4]. It solves the problem of generating spatially uncorrelated noise values for procedural generation and voxel shaders without storing large lookup tables [S1, S2, unofficial][S4]. It differs from its siblings [Deterministic LCG Noise Generation](2160-deterministic-lcg-noise-generation.md) and [Incremental Random Number Generation](4898-incremental-random-number-generation.md) by being coordinate-dependent (stateless) rather than stateful or sequential, making it suitable for random access in parallel rendering pipelines [G].

## How it works
**Inputs:** A coordinate vector $p$ (typically `vec2` or `vec3` representing pixel or voxel indices) [S1, S2, unofficial][S4].
**Outputs:** A single floating-point value $r \in [0, 1)$ [S1, S2, unofficial][S4].

**Data Structures:** None. Pure function.

**Parameters:**
*   Constants: The specific irrational constants used for mixing. Two common sets exist:
    1.  `vec2(127.1, 311.7)` and multiplier `43758.5453123` [S1, S2, unofficial][S4].
    2.  `vec2(12.9898, 78.233)` and multiplier `43758.5453` [S2, unofficial][S4].
    3.  `0.1031`, `33.33` for sin-free variants [S4].
    4.  For 3D coordinates, the constant vector extends to `vec3(127.1, 311.7, 74.7)` with the same multiplier [S1, unofficial].

**Steps:**
1.  **Dot Product:** Compute the dot product of the input coordinate $p$ and a constant vector $C$ [S1, S2, unofficial][S4]. This mixes the spatial components into a single scalar [G].
    $$ h = p \cdot C $$
2.  **Sine Transformation:** Apply the sine function to the dot product result $h$ [S1, S2, unofficial][S4].
    $$ s = \sin(h) $$
3.  **Scaling:** Multiply by a large constant $K$ to shift the significant digits of the sine result [S1, S2, unofficial][S4].
    $$ m = s \times K $$
4.  **Fractional Part:** Extract the fractional part to normalize the result to $[0, 1)$ [S1, S2, unofficial][S4].
    $$ r = m - \lfloor m \rfloor $$

**Pseudocode (Sin-based, 2D):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fract(x):
    return x - math.floor(x)

def hash12(p_x, p_y):
    # Constants from [S1, S2, unofficial][S4]
    C_x = 127.1
    C_y = 311.7
    K = 43758.5453123
    
    # Step 1: Dot product
    h = p_x * C_x + p_y * C_y
    
    # Step 2: Sine
    s = math.sin(h)
    
    # Step 3 & 4: Scale and fractional part
    r = fract(s * K)
    
    return r
```

**Pseudocode (Sin-free, 2D, Cross-platform stable):**
*Note: This variant avoids `sin()` to prevent precision drift between CPU and GPU math libraries [S4].*
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fract(x):
    return x - math.floor(x)

def hash12_sin_free(p_x, p_y):
    # Constants from [S4]
    SCALE = 0.1031
    
    # Step 1: Initial fract and expansion to vec3 (p.xyx)
    p3 = [fract(p_x * SCALE), fract(p_y * SCALE), fract(p_x * SCALE)]
    
    # Step 2: Dot mixing (p3.yzx + 33.33)
    mix_vec = [p3[2] + 33.33, p3[0] + 33.33, p3[1] + 33.33]
    dot_val = p3[0]*mix_vec[0] + p3[1]*mix_vec[1] + p3[2]*mix_vec[2]
    
    p3 = [p3[0] + dot_val, p3[1] + dot_val, p3[2] + dot_val]
    
    # Step 3: Final mix and fract
    r = fract((p3[0] + p3[1]) * p3[2])
    
    return r
```

**Edge Cases and Pitfalls:**
*   **Precision Sensitivity:** The sin-based variant is sensitive to floating-point precision differences between hardware (e.g., GPU vs. CPU) [S4].
*   **Statistical Quality:** The `fract(sin(dot(...)))` implementation may have statistical shortcomings (e.g., lattice artifacts, non-uniform distribution in higher dimensions) [S1, unofficial]. Sin-based hashes are precision-sensitive on some GPUs [S4].
*   **Degenerate Input:** If $p$ is very large, the dot product may lose precision before the sine operation [G].

## Subtopics

### [Deterministic Integer Hashing](4149-deterministic-integer-hashing.md)
Deterministic Integer Hashing is a pseudo-random number generator that uses 32-bit integer bit-mixing operations to produce identical results across CPU (TypeScript/JavaScript) and GPU (GLSL) environments. It differs from floating-point hashers (like the parent [Hash-based Pseudo-Random Number Generator](2896-hash-based-pseudo-random-number-generator.md)) by avoiding sine and dot-product operations that drift between math libraries. Choose this when cross-platform reproducibility is critical and integer coordinates are available.

### [Permutation Table Generation](4174-permutation-table-generation.md)
Generates a shuffled permutation table of size 512 using a seeded random shuffle, then duplicates the first 256 entries to avoid modulo operations. It provides the lookup structure for [Hash-based Pseudo-Random Number Generator](2896-hash-based-pseudo-random-number-generator.md). Choose this when avoiding arithmetic hash collisions is necessary for value noise.

### Xorshift Random Number Generator
A random number generation strategy using a 64-bit Xorshift RNG instance per pixel [S5, unofficial]. State is stored in a separate buffer to avoid shared state synchronization bottlenecks, allowing parallelization over pixels [S5, unofficial]. Choose this when sequential or correlated random numbers are needed per pixel rather than coordinate-based hashing [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$. Requires a few floating-point operations (dot, sin, mul, fract) [G].
*   **Memory Complexity:** $O(1)$. No storage required [G].
*   **Strengths:** Stateless, deterministic, fast to compute, and requires no memory storage [S1, S2, unofficial][S4].
*   **Limitations:** The `fract(sin(dot(...)))` implementation may have statistical shortcomings [S1, unofficial]. Sin-based hashes are precision-sensitive on some GPUs [S4].
*   **When to use:** Fast procedural generation, voxel shaders, and real-time rendering where speed outweighs statistical rigor [S1, S2, unofficial][S4].
*   **When not to use:** High-quality Monte Carlo integration or cross-platform deterministic simulation requiring bit-exact results, where statistical shortcomings or precision drift cause artifacts [S1, unofficial][S4].

## Background
The `fract(sin(dot(...)))` hash function is a common idiom in shader programming [S1, unofficial][S4]. It is cited as possibly originating from Rey 1998, tested by TestU01 [S3, unofficial]. It is common in shaders and used in voxel-world shaders and procedural generation codebases [S1, S2, unofficial][S4].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] Minecraft Voxel DDA Raycast - Shadertoy, https://www.shadertoy.com/view/WccyWl, fetched 2026-10-26 (unofficial)
[S3] fargiolas/qvrc, https://github.com/fargiolas/qvrc, fetched 2026-10-26 (unofficial)
[S4] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
[S5] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
