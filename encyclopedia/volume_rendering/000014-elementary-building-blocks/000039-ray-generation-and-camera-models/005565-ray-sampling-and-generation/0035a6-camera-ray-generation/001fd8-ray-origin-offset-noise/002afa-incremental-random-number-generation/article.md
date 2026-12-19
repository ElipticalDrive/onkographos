# Incremental Random Number Generation
Also called: Golden Ratio Random, Quasi-Monte Carlo Random

## Overview
Incremental Random Number Generation is a pseudo-random number generator method that produces low-discrepancy sequences using the golden ratio constant to ensure uniform distribution properties [S1, unofficial]. It differs from sibling methods like deterministic Linear Congruential Generators and hash-based PRNGs by relying on additive increments of irrational constants to achieve quasi-Monte Carlo sampling characteristics [G].

## How it works
**Inputs:** A current random state value (scalar for 1D, vector for 2D) [S1, unofficial].
**Outputs:** A new random state value with the same dimensionality as the input [S1, unofficial].
**Data Structures:** Not given in the sources [S1, unofficial]. The method operates on standard floating-point scalars or vectors [S1, unofficial].
**Parameters:** 
- $\phi$ (Golden Ratio): $0.6180339887$ [S1, unofficial].
- $\pi$ (Pi): $3.1415926538$ [S1, unofficial].

**Steps:**
1. **1D Generation**: Add the product of the golden ratio and 4 to the current state, then take the fractional part [S1, unofficial].
   Formula:
   $$ r_{i+1} = \{ r_i + 4 \phi \} $$
   Where $\{ \cdot \}$ denotes the fractional part operation ($x - \lfloor x \rfloor$) [S1, unofficial].
2. **2D Generation**: Add a vector containing the golden ratio and $\pi$ to the current 2D state, then take the fractional part of each component [S1, unofficial].
   Formula:
   $$ r_{i+1} = \{ r_i + (\phi, \pi) \} $$
   Where addition and fractional part are applied component-wise [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

GOLDEN_RATIO = 0.6180339887
PI = 3.1415926538

def fract(x: float) -> float:
    return x - math.floor(x)

def incremental_rand_1d(rand: float) -> float:
    return fract(rand + GOLDEN_RATIO * 4)

def incremental_rand_2d(rand: tuple[float, float]) -> tuple[float, float]:
    return (fract(rand[0] + GOLDEN_RATIO), fract(rand[1] + PI))
```

**Edge Cases and Pitfalls:**
- **Precision**: Floating-point precision errors may accumulate over many iterations, potentially reducing the low-discrepancy properties [G].
- **Degenerate Input**: The method is deterministic; identical inputs always produce identical outputs [G].

## Subtopics

### [Blue Noise Jitter Generator](5093-blue-noise-jitter-generator.md)
Combines precomputed lookup tables, golden-ratio temporal shifts, and Halton sequences for subpixel jitter. Choose when low-discrepancy blue noise is required for temporal stability.

### [Hammersley Sampling](8569-hammersley-sampling.md)
Generates 2D low-discrepancy samples using a linear sequence and radical inverse in base 2. Choose when structured 2D stratification is needed, accepting potential correlations in higher dimensions.

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample [G].
- **Memory Complexity**: $O(1)$ [G].
- **Strengths**: Good distribution properties for 1D and 2D sampling [S1, unofficial].
- **Limitations**: Not suitable for high-dimensional sampling without modification [G].
- **When to Use**: Suitable for sampling in ray tracing where simplicity is prioritized [S1, unofficial].
- **When Not to Use**: When high-dimensional stratification or strict statistical independence is required [G].

## Background
The method originates from the use of the golden ratio in quasi-Monte Carlo sampling techniques [G]. This specific implementation, using additive increments of the golden ratio and $\pi$, is found in voxel ray tracing demos [S1, unofficial].

## Sources
[S1] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
