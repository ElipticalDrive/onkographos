# Ray Origin Offset Noise

Also called: Noise Generation for Ray Offset, Ray Offset Noise

## Overview
Ray Origin Offset Noise is a technique used in volume rendering to perturb the starting position of a ray march, thereby avoiding banding artifacts caused by regular sampling patterns [S1, unofficial]. It builds on [Camera Ray Generation](7456-camera-ray-generation.md) by injecting a deterministic pseudo-random offset into the ray origin before traversal, distinguishing itself from sibling methods that focus on payload management or traversal setup rather than initial sampling perturbation.

## How it works
**Inputs and Outputs:**
- Input: 2D screen coordinates or ray indices ($u, v$).
- Output: A pseudo-random floating-point value $r \in [0, 1)$ used to offset the ray origin.

**Data Structures:**
- The hash-based method requires no persistent data structures [S1, unofficial].
- The type-dispatched wrapper requires a dummy parameter of the target type to enable runtime type checking [S2, unofficial].

**Steps:**
1. Calculate a dot product of the input coordinates $uv$ and a constant unit vector scaled by $79.30408$ [S1, unofficial].
2. Apply the sine function to the result [S1, unofficial].
3. Multiply by $43758.5453$ [S1, unofficial].
4. Extract the fractional part to normalize the result to $[0, 1)$ [S1, unofficial].

**Formula:**
$$ r = \text{fract}(\sin(\text{dot}(uv, \mathbf{c}) \times 79.30408) \times 43758.5453) $$
where $\mathbf{c}$ is a unit vector (typically $[1.0, 1.0]$) [S1, unofficial].

**Parameters:**
- Constant multiplier: $79.30408$ [S1, unofficial].
- Scaling factor: $43758.5453$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: The hash function relies on floating-point arithmetic; ensure consistent precision across platforms if deterministic results are required [S1, unofficial].
- Banding: Without this offset, regular ray spacing can cause visible banding artifacts in homogeneous volumes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_origin_offset_noise(u, v):
    """Generates a pseudo-random value for ray origin offsetting."""
    c = [1.0, 1.0]  # Unit vector constant
    dot_val = u * c[0] + v * c[1]
    sin_val = math.sin(dot_val * 79.30408)
    scaled_val = sin_val * 43758.5453
    r = scaled_val - math.floor(scaled_val)  # fract()
    return r
```

## Subtopics

### [Deterministic LCG Noise Generation](2160-deterministic-lcg-noise-generation.md)
Deterministic LCG Noise Generation is a pseudo-random number generator that produces normalized floating-point values in the range $[-1, 1]$ using linear congruential recurrence and bit-shifting normalization. It is used in volume rendering to provide deterministic noise for ray origin offsetting, thereby avoiding banding artifacts during ray marching. It differs from hash-based PRNGs by relying on sequential state updates rather than spatial hashing, and from incremental methods by its fixed modular arithmetic structure.

### [Hash-based Pseudo-Random Number Generator](2896-hash-based-pseudo-random-number-generator.md)
A deterministic pseudo-random number generator that maps integer or floating-point coordinates to a uniform random value in $[0, 1)$ using fast arithmetic operations (dot products, sine, and fractional parts). It solves the problem of generating spatially uncorrelated noise values for procedural generation and voxel shaders without storing large lookup tables. It differs from its siblings [Deterministic LCG Noise Generation](2160-deterministic-lcg-noise-generation.md) and [Incremental Random Number Generation](4898-incremental-random-number-generation.md) by being coordinate-dependent (stateless) rather than stateful or sequential, making it suitable for random access in parallel rendering pipelines [G].

### [Incremental Random Number Generation](4898-incremental-random-number-generation.md)
Incremental Random Number Generation is a pseudo-random number generator method that produces low-discrepancy sequences using the golden ratio constant to ensure uniform distribution properties. It differs from sibling methods like deterministic Linear Congruential Generators and hash-based PRNGs by relying on additive increments of irrational constants to achieve quasi-Monte Carlo sampling characteristics [G].

### Type-Dispatched Standard Library RNG Wrapper
A type-dispatched random number generator that produces uniformly distributed values within the representable range of a given C++ primitive type [S2, unofficial].

**Steps:**
1. Check the runtime type of the dummy parameter using `typeid(dummy)` [S2, unofficial].
2. For each supported type, cast `rand()` to float, divide by `RAND_MAX`, scale to the type's min/max range, and cast to the target type [S2, unofficial].
3. Return the result [S2, unofficial].
4. If the type is unsupported, print an error message to `std::cout` [S2, unofficial].

**Parameters:**
- `RAND_MAX`: The maximum value returned by `rand()`, used as the denominator for normalization to $[0, 1]$ [S2, unofficial].

**Code:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
float frn = static_cast<float>(rand()) / (static_cast<float>(RAND_MAX));
half hrn(frn);
return hrn;
```

**Pitfalls:**
- The expression `RAND_MAX / (MAX_CHAR - MIN_CHAR)` performs integer division before the outer float cast, truncating the divisor. This is mitigated by casting `RAND_MAX` to float first: `static_cast<float>(RAND_MAX / (MAX_CHAR - MIN_CHAR))` [S2, unofficial].

**Complexity:**
- $O(1)$ time per call, $O(1)$ memory. Type dispatch uses `typeid` at runtime [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Hash-based method: $O(1)$ time, $O(1)$ memory [S1, unofficial].
- Type-dispatched wrapper: $O(1)$ time, $O(1)$ memory [S2, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- The hash-based method scales well with parallel execution as it is stateless [G].
- The LCG method requires careful handling of state in parallel contexts [G].

**Strengths and Limitations:**
- Strengths: Avoids banding artifacts [S1, unofficial]; no storage overhead for hash-based method [S1, unofficial].
- Limitations: Hash-based method may have correlations if not carefully designed [G]; LCG method requires state management [G].

**When to Use:**
- Use hash-based method for parallel, stateless ray generation [G].
- Use LCG method when deterministic, sequential noise is required [G].

## Background
**Origin:**
- The hash-based method is described in the context of volumetric ray casting [S1, unofficial].
- The type-dispatched wrapper is part of a benchmarking script for parallel volume rendering [S2, unofficial].

**History and Development:**
- Not given in the sources.

**Where it is Used:**
- Volume rendering, specifically in ray marching algorithms to improve visual quality [S1, unofficial].

## Sources
[S1] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S2] marwan-abdellah/ParallelFVRBenchmarkingScripts, https://github.com/marwan-abdellah/ParallelFVRBenchmarkingScripts, fetched 2026-10-26 (unofficial)
