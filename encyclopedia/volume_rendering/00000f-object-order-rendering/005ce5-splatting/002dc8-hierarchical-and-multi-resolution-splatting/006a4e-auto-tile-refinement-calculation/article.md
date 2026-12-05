# Auto Tile Refinement Calculation


## Overview
Auto Tile Refinement Calculation determines the number of root tiles required to distribute splats evenly across a tiling hierarchy, preventing over-refinement by ensuring a minimum density of splats per leaf node [S1, unofficial].

## How it works
**Inputs:**
- $N$: Total number of splats in the scene [S1, unofficial].
- $L$: Leaf limit parameter (maximum splats allowed per leaf node before further subdivision is considered) [S1, unofficial].
- $r$: Sampling rate per level (geometric reduction factor) [S1, unofficial].
- $\text{maxDepth}$: Maximum allowed depth of the tiling hierarchy [S1, unofficial].

**Outputs:**
- $T$: The calculated number of root tiles (tile refinement count) [S1, unofficial].

**Data Structures:**
The method operates on scalar values without requiring complex data structures [G].

**Parameters:**
- `AUTO_TILE_REFINEMENT_LEAF_LIMIT_MULTIPLIER`: Multiplier applied to $L$. Default value is 5 [S1, unofficial].
- `AUTO_TILE_REFINEMENT_MIN_SPLATS_PER_ROOT_TILE`: Absolute minimum number of splats required per root tile. Default value is 5000 [S1, unofficial].

**Steps:**
1. Calculate the effective maximum depth $D$:
   $$ D = \max(0, \lfloor \text{maxDepth} \rfloor) $$ [S1, unofficial].
2. Calculate the depth factor $F$:
   - If $D \le 0$ or $r$ is not finite, $F = 1$ [S1, unofficial].
   - Otherwise, $F = (1/r)^D$ [S1, unofficial].
3. Calculate the target splat capacity per root tile $S$:
   $$ S = \max(L \times 5, 5000) $$ [S1, unofficial].
4. Calculate the denominator:
   $$ \text{denominator} = S \times F $$ [S1, unofficial].
5. Determine $T$:
   - If $D \le 0$, $N$ or $\text{denominator}$ is not finite, $\text{denominator} \le 0.0$, or $N \le \text{denominator}$, return $T = 1$ [S1, unofficial].
   - Otherwise, compute $T = \max(1, \lceil N / \text{denominator} \rceil)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_tile_refinement(N, L, r, max_depth):
    # Step 1: Effective maximum depth
    D = max(0, math.floor(max_depth))

    # Step 2: Depth factor
    if D <= 0 or not math.isfinite(r):
        F = 1.0
    else:
        F = (1.0 / r) ** D

    # Step 3: Target splat capacity per root tile
    S = max(L * 5, 5000)

    # Step 4: Denominator
    denominator = S * F

    # Step 5: Determine T
    if D <= 0 or not math.isfinite(N) or not math.isfinite(denominator) or denominator <= 0.0 or N <= denominator:
        return 1

    T = max(1, math.ceil(N / denominator))
    return T
```

**Edge Cases and Pitfalls:**
- **Non-finite inputs:** If $N$ or $r$ are NaN or Infinity, the method defaults to returning 1 tile to prevent invalid hierarchy generation [S1, unofficial].
- **Zero or Negative Denominator:** If the denominator is zero or negative, the method returns 1 tile [S1, unofficial].
- **Small N:** If the splat count $N$ is less than or equal to the denominator, a single root tile is sufficient, so $T=1$ [S1, unofficial].

## Subtopics

### [Auto Max Depth Calculation](20585-auto-max-depth-calculation.md)
Calculates the maximum octree depth for 3D Tiles tiling based on the input splat count and a target splat density per leaf node. It ensures that the tiling hierarchy does not become excessively deep by capping the refinement level based on a global density heuristic, preventing over-refinement in the parent [Auto Tile Refinement Calculation](20583-auto-tile-refinement-calculation.md).

### [Shell Space Renderer](21180-shell-space-renderer.md)
The Shell Space Renderer is a dedicated rendering method for visualizing membrane proteins by placing Wang square tiles within an adaptive volumetric shell layer surrounding a proxy mesh. It solves the problem of rendering intricate hierarchical structural detail (mesostructures and nanostructures) without storing transformation matrices for every instance, instead computing them on the fly during ray traversal to minimize memory footprint. It sets itself apart from standard two-level acceleration structures by employing a three-level tree (µLAS, mLAS, nLAS) that allows for virtual instancing of geometric detail, distinguishing it from the Core Space Renderer which handles soluble components using AABBs in a core grid.

## Operating characteristics
- **Time Complexity:** $O(1)$. The calculation involves a fixed number of arithmetic operations and comparisons [G].
- **Memory Complexity:** $O(1)$. No additional memory is allocated beyond scalar variables [G].
- **Strengths:** Prevents excessive root-level subdivision, ensuring that each root tile contains a sufficient density of splats to justify the overhead of tile management [G].
- **Limitations:** It is a heuristic based on global counts and does not account for spatial distribution or clustering of splats [G].
- **When to use:** When initializing a 3D Tiles hierarchy for Gaussian splats or point clouds where uniform distribution is assumed or desired [G].
- **When not to use:** When the scene has highly non-uniform density that requires spatial-aware partitioning rather than count-based partitioning [G].

## Background
The method originates from the `3DGS-PLY-3DTiles-Converter` project, an unofficial tool for converting Gaussian Splatting PLY files into 3D Tiles format [S1, unofficial]. It was designed to address the problem of over-refinement in the tiling hierarchy, ensuring that the generated tileset is efficient for web-based rendering [S1, unofficial].

## Sources
[S1] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
