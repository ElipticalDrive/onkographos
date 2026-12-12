# First Active Voxel Detection

Also called: firstActive

## Overview
First Active Voxel Detection determines if a ray intersects an active value at any level of a hierarchical grid and identifies the first such voxel or tile [S1, S2][S3, unofficial]. It solves the problem of efficiently locating the start of meaningful data in sparse volumes by performing empty-space ray-marching across all hierarchy levels [S1, S2][S3, unofficial]. Unlike sibling methods that may traverse deeper into the hierarchy for sampling or compute precise intersection bounds for surfaces, this method provides a fast, binary validity test to skip stale or unloaded bricks during ray casting [S1][S3, unofficial]. It builds on [Hierarchical Grid Traversal](2560-hierarchical-grid-traversal.md) by utilizing a Hierarchical Digital Differential Analyzer (HDDA) to skip empty space [S2].

## How it works
**Inputs and Outputs:**
- `ray`: A ray object containing start position, direction, and time bounds ($t_0, t_1$) [S1, S2][S3, unofficial].
- `acc`: An accessor object providing access to the hierarchical grid structure [S1, S2].
- `ijk`: An output coordinate object updated with the index of the first active voxel or tile [S1, S2][S3, unofficial].
- `t`: An output float updated with the intersection time along the ray [S1, S2][S3, unofficial].

**Data Structures:**
- The method relies on the `AccT` accessor type and `RayT` ray type [S1, S2].
- The `Coord` type represents the integer grid coordinates [S3, unofficial].
- The `HDDA` (Hierarchical Digital Differential Analyzer) is used internally to step through the hierarchy [S2][S3, unofficial].

**Steps:**
1. Clip the ray to the root bounding box of the accessor (`acc.root().bbox()`) [S3, unofficial].
2. Check if the ray's end time $t_1$ exceeds a large threshold (e.g., $10^{20}$). If so, return `false` [S3, unofficial].
3. Initialize the step size delta to $1.0001$ [S3, unofficial].
4. Initialize the current time $t$ to the ray's start time $t_0$ [S3, unofficial].
5. Initialize the current coordinate `ijk` to the floor of the ray's start position: `ijk = RoundDown<Coord>(ray.start())` [S3, unofficial].
6. Loop while the voxel at `ijk` is not active (`!acc.isActive(ijk)`):
   a. Call `hdda.step()` to advance the hierarchical traversal [S3, unofficial].
   b. If `hdda.step()` returns `false`, return `false` (no active voxel found) [S3, unofficial].
   c. Update $t$ to `hdda.time() + Delta` [S3, unofficial].
   d. Update `ijk` to `RoundDown<Coord>(ray(t))` [S3, unofficial].
7. If the loop completes, set `t` to the final intersection time and `ijk` to the final coordinate [S1, S2][S3, unofficial].
8. Return `true` [S3, unofficial].

**Formulas:**
- $t_{new} = t_{hdda} + \Delta$, where $\Delta = 1.0001$ [S3, unofficial].
- $ijk_{new} = \lfloor ray(t_{new}) \rfloor$ [S3, unofficial].

**Parameters:**
- `Delta`: A small constant offset added to the HDDA time to ensure forward stepping, typically $1.0001$ [S3, unofficial].
- `RayT`: The type of the ray, including methods for start position, direction, and time bounds [S1, S2].
- `AccT`: The type of the accessor, providing `isActive(ijk)` and root bounding box access [S1, S2].

**Edge Cases and Pitfalls:**
- If the ray does not intersect the root bounding box, the method should return `false` [S3, unofficial].
- Precision issues may arise if the ray start position is exactly on a voxel boundary; using `RoundDown` ensures consistent integer indexing [S3, unofficial].
- The large threshold for $t_1$ ($10^{20}$) handles rays with effectively infinite length [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def firstActive(ray, acc):
    # Clip ray to root bounding box
    bbox = acc.root().bbox()
    if not ray.intersects(bbox):
        return False
    
    # Check for infinite ray
    if ray.t1() > 1e20:
        return False
    
    Delta = 1.0001
    t = ray.t0()
    ijk = floor(ray.start())
    
    # HDDA initialization is assumed to be handled internally or via acc
    # The loop advances the HDDA until an active voxel is found
    while not acc.isActive(ijk):
        # Advance hierarchical traversal
        if not hdda_step():
            return False
        
        t = hdda.time() + Delta
        ijk = floor(ray.point_at(t))
        
    return True
```
Note: The pseudocode abstracts the internal `hdda` state management, which is typically encapsulated within the accessor or a dedicated marcher class [S2]. The `hdda_step()` function advances the traversal to the next active tile or voxel level [S3, unofficial].

## Subtopics

### [Brick Active Check](5061-brick-active-check.md)
Determines whether a specific brick contains active data using a precomputed bit-mask. It serves as a fast filtering step in ray-grid traversal to skip stale or unloaded bricks, unlike sibling methods that traverse deeper or compute intersection bounds.

## Operating characteristics
- **Time Complexity:** Depends on the depth of the hierarchy and the density of active voxels. In sparse volumes, it is significantly faster than linear traversal due to empty-space skipping [S1, S2][S3, unofficial].
- **Memory Complexity:** Low, as it primarily uses stack space for recursion and a small amount of state for the HDDA [S2].
- **Strengths:** Efficiently skips large empty regions in hierarchical grids [S1, S2][S3, unofficial].
- **Limitations:** Requires a hierarchical grid structure and an accessor that supports `isActive` queries [S1, S2].
- **When to use:** When rendering sparse volumes and needing to quickly determine if a ray hits any active data before proceeding to more expensive sampling or intersection tests [S1][S3, unofficial].
- **When not to use:** For dense volumes where empty-space skipping provides little benefit, or when precise surface intersection is required immediately [S1][S3, unofficial].

## Background
First Active Voxel Detection is part of the OpenVDB library, specifically in the NanoVDB implementation, designed for high-performance volume rendering [S1, S2]. It was developed to optimize ray traversal in large, sparse datasets by leveraging hierarchical data structures [S2]. The method is widely used in scientific visualization and VFX pipelines where efficient handling of sparse volumes is critical [S1, S2].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] nanovdb/util/HDDA.h File Reference - OpenVDB, https://academysoftwarefoundation.github.io/openvdb/HDDA_8h.html, fetched 2026-10-25
[S3] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
