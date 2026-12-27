# Evaluation Cache

Also called: CachedEval, EvalCache

## Overview
Evaluation Cache is a data structure optimization that eliminates redundant geometric or field evaluations by caching computed values at shared grid corners [G]. It solves the problem of repeated interpolation or isosurface intersection calculations for adjacent voxels that share common vertices [G]. Unlike sibling methods that optimize memory access patterns (e.g., [Brick-based storage and caching](4138-brick-based-storage-and-caching.md)) or traversal order (e.g., [Dual Grid Traversal](1233-dual-grid-traversal.md)), Evaluation Cache optimizes computational redundancy by ensuring each unique geometric corner is evaluated only once, regardless of how many adjacent cells reference it [G].

## How it works
**Inputs and Outputs:**
- Input: A discretized 3D domain $\Omega$ with cell size $\Delta x, \Delta y, \Delta z$ and origin $\mathbf{x}_0$ [G].
- Output: A cache structure mapping quantized grid positions to precomputed values [G].

**Data Structures:**
The exact data structures and field layouts are not given in the sources. [G] A standard implementation uses a hash map or dense array keyed by quantized corner coordinates, storing a scalar value and an optional 3D gradient vector.

**Quantized Grid Position:**
Not given in the sources. [G] Standard practice encodes corner indices ($0 \dots 7$) into coordinate offsets to create a unique global key for the lattice.

**Conversion to World Space:**
Not given in the sources. [G] World coordinates are recovered by multiplying the quantized integer position by the cell size and adding the domain origin.

**Algorithm Steps:**
1. Iterate over the cells or processing units requiring corner evaluations [G].
2. For each corner, compute its quantized grid position key [G].
3. Check if the key exists in the cache [G].
4. If it exists, retrieve the cached value and gradient [G].
5. If it does not exist:
   a. Convert the quantized position to world space [G].
   b. Evaluate the scalar field and gradient at the world position [G].
   c. Store the result in the cache under the quantized key [G].
6. Proceed with the next corner or cell [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from typing import Dict, Tuple, Optional, List

class CachedEval:
    def __init__(self, value: float, gradient: Optional[Tuple[float, float, float]]):
        self.value = value
        self.gradient = gradient

class EvalCache:
    def __init__(self):
        self.entries: Dict[Tuple[int, int, int], CachedEval] = {}

def get_quantized_grid_pos(cell_idx: Tuple[int, int, int], corner_idx: int) -> Tuple[int, int, int]:
    # Not given in the sources. Standard encoding: corner bits map to X, Y, Z offsets.
    cx = corner_idx & 1
    cy = (corner_idx >> 1) & 1
    cz = (corner_idx >> 2) & 1
    return (cell_idx[0] + cx, cell_idx[1] + cy, cell_idx[2] + cz)

def quantized_to_world(pos: Tuple[int, int, int], origin: Tuple[float, float, float], cell_size: Tuple[float, float, float]) -> Tuple[float, float, float]:
    # Not given in the sources. Standard linear mapping.
    return (
        origin[0] + pos[0] * cell_size[0],
        origin[1] + pos[1] * cell_size[1],
        origin[2] + pos[2] * cell_size[2]
    )

def evaluate_field(p: Tuple[float, float, float]) -> Tuple[float, Tuple[float, float, float]]:
    # [G] Sources do not provide the field evaluation function.
    # Implement user-defined scalar field and gradient computation here.
    return 0.0, (0.0, 0.0, 0.0)

def process_cells(cells: List[Tuple[int, int, int]], cache: EvalCache, origin: Tuple[float, float, float], cell_size: Tuple[float, float, float]):
    for cell_idx in cells:
        for corner_idx in range(8):
            grid_pos = get_quantized_grid_pos(cell_idx, corner_idx)
            if grid_pos in cache.entries:
                cached = cache.entries[grid_pos]
                val = cached.value
                grad = cached.gradient
            else:
                world_pos = quantized_to_world(grid_pos, origin, cell_size)
                val, grad = evaluate_field(world_pos)
                cache.entries[grid_pos] = CachedEval(value=val, gradient=grad)
            # Use val and grad for this cell's processing
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Corners on the domain boundary must be handled correctly to avoid out-of-bounds memory access if the cache is backed by a fixed-size array, though a hash map avoids this [G].
- **Precision:** Floating-point rounding during world-space conversion and field evaluation can cause cache misses for geometrically identical corners; using integer-quantized keys mitigates this [G].
- **Cache Size:** The cache grows with the number of unique corners [G]. Exact memory complexity is not given in the sources.

## Subtopics

### [Edge Point Caching](891-edge-point-caching.md)
Edge Point Caching eliminates redundant linear interpolation calculations for isosurface intersection points on cube edges shared between adjacent voxels in the Marching Cubes algorithm. It differs from standard Marching Cubes by maintaining a lookup structure that ensures each geometric edge is interpolated only once, regardless of how many adjacent cubes share it. This is a specific application of the Evaluation Cache principle focused on edge intersections rather than corner values.

### [Volume Access Caching](2125-volume-access-caching.md)
Volume Access Caching caches the back sample from the current integration step for use in the next iteration, ensuring the number of texture accesses to volume data remains exactly $N$ for $N$ iterations regardless of the integration order. It sets itself apart from sibling methods like [Edge Point Caching](891-edge-point-caching.md) by reusing intermediate sample values across consecutive iterations of the same ray. This optimizes ray casting performance rather than mesh generation.

### Radiance Caching with Visibility
Radiance Caching with Visibility extends standard radiance caching by considering visibility during interpolation [S2]. It uses the second-order Hessian error metric to determine whether the interpolation error is acceptable, thereby considering visibility [S2]. This approach produces results with higher quality than those of Jarosz et al. [57], as it accounts for occlusion differences between stored sparse sample points and newly calculated points [S2].

## Operating characteristics
- **Time Complexity:** Reduces the number of field evaluations from $O(V \cdot C)$ to $O(C)$, where $V$ is the number of voxels and $C$ is the number of unique corners [G]. Exact complexity bounds are not given in the sources. Hash map lookups are $O(1)$ on average [G].
- **Memory Complexity:** Not given in the sources. The cache stores a scalar and optionally a 3D vector per unique corner [G].
- **Strengths:** Significant reduction in computational cost for isosurface extraction (e.g., Marching Cubes) and other voxel-based algorithms that repeatedly evaluate shared vertices [G].
- **Limitations:** Requires additional memory for the cache [G]. Hash map overhead may be non-negligible for very small domains [G]. Not directly applicable to ray casting without adaptation (see [Volume Access Caching](2125-volume-access-caching.md)) [G].
- **When to Use:** When generating meshes from volumetric data or when multiple adjacent cells require identical corner evaluations [G].
- **When Not to Use:** For pure ray casting where samples are along a ray and not shared between adjacent voxels in the same way, or when memory is extremely constrained [G].

## Background
Evaluation Cache is a technique derived from manifold dual contouring and other isosurface extraction algorithms where shared geometric features (corners, edges) are evaluated multiple times [G]. The specific implementation details, data structures, and quantization formulas are not given in the sources. The concept of caching evaluations to avoid redundancy is a general optimization in computer graphics [G]. Radiance caching with visibility, a related concept for volume rendering, was developed by Marco et al. to improve quality over earlier methods by Jarosz et al. [S2].

## Sources
[S1] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
