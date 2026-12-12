# AABB Voxel Intersection

Also called: Brute-force voxel AABB test, Voxel AABB Collision Detection, Voxel Grid Collision Check, Voxel Sprite AABB Intersection, getCollisions

## Overview
AABB Voxel Intersection determines whether an Axis-Aligned Bounding Box (AABB) overlaps with any solid voxel in a voxel world by iterating through all integer grid coordinates covered by the box [S1, S3, S4, unofficial]. It serves as the fundamental collision detection primitive for voxel engines, distinct from ray-based traversal methods by checking discrete cell occupancy rather than continuous ray intersection [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An AABB defined by minimum and maximum coordinates $(min_x, min_y, min_z)$ and $(max_x, max_y, max_z)$, and a voxel world access function `is_solid(x, y, z)` or `getVoxel(x, y, z)` [S1, S3, S4, unofficial].
- Output: A boolean indicating overlap [S1, S3, S4, unofficial], or a collision map mapping face directions to arrays of collision positions [S2, unofficial].

**Data Structures:**
- The voxel world is typically accessed via integer coordinates $(x, y, z)$ [S3, S4, unofficial].
- In sprite-based implementations, voxels are stored in local offset arrays relative to the sprite's position [S1, unofficial].
- Collision results may be structured as a dictionary mapping face directions (`back`, `bottom`, `down`, `forward`, `left`, `middle`, `right`, `top`, `up`) to arrays of collision positions [S2, unofficial].

**Steps:**
1. **Compute Bounds:** Determine the integer grid range covered by the AABB. To handle floating-point precision issues at boundaries, a small epsilon $\epsilon$ is added to the minimums and subtracted from the maximums before flooring [S3, unofficial].
   $$ x_{min} = \lfloor min_x + \epsilon \rfloor, \quad x_{max} = \lfloor max_x - \epsilon \rfloor $$
   $$ y_{min} = \lfloor min_y + \epsilon \rfloor, \quad y_{max} = \lfloor max_y - \epsilon \rfloor $$
   $$ z_{min} = \lfloor min_z + \epsilon \rfloor, \quad z_{max} = \lfloor max_z - \epsilon \rfloor $$
   Typical value for $\epsilon$ is $0.01$ [S3, unofficial]. For player-sized boxes, specific dimensions like half-width $w=0.35$ and height $h=2.0$ are used to derive bounds [S4, unofficial].

2. **Iterate:** Loop through all integer coordinates $(x, y, z)$ within the computed range. The iteration order varies by implementation: z-y-x in [S1, unofficial], and x-y-z in [S3, S4, unofficial]. The loop must cover the entire volume.

3. **Check Solidity:** For each coordinate, query the voxel state.
   - If using a global world grid: Check if `world.is_solid_at(x, y, z)` returns true [S3, unofficial].
   - If using sprite-based local grids: Calculate local offsets $(x - pos_x, y - pos_y, z - pos_z)$ for both the current sprite and the other sprite, then check if both corresponding voxels are non-null [S1, unofficial].
   - If using block-based access: Call `getVoxel(x, y, z)` and check if the result indicates a solid block (e.g., value $> 0$) [S4, unofficial].

4. **Return Result:** If any solid voxel is found, return true (collision detected) [S1, S3, S4, unofficial]. If the loops complete without finding a solid voxel, return false [S1, S3, S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def aabb_voxel_intersection(aabb_min, aabb_max, is_solid, epsilon=0.01):
    """
    Checks if an AABB intersects any solid voxel in the world.
    
    Args:
        aabb_min: Tuple (min_x, min_y, min_z)
        aabb_max: Tuple (max_x, max_y, max_z)
        is_solid: Function(x, y, z) -> bool
        epsilon: Float safety margin for boundary precision
        
    Returns:
        bool: True if collision detected, False otherwise
    """
    # Compute integer bounds with epsilon safety margin [S3, unofficial]
    min_x = math.floor(aabb_min[0] + epsilon)
    max_x = math.floor(aabb_max[0] - epsilon)
    min_y = math.floor(aabb_min[1] + epsilon)
    max_y = math.floor(aabb_max[1] - epsilon)
    min_z = math.floor(aabb_min[2] + epsilon)
    max_z = math.floor(aabb_max[2] - epsilon)
    
    # Iterate through all voxels in the bounding box [S3, unofficial]
    for z in range(min_z, max_z + 1):
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                if is_solid(x, y, z):
                    return True
                    
    return False
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point coordinates near voxel boundaries can cause incorrect flooring. Using an epsilon margin prevents missing voxels due to precision errors [S3, unofficial].
- **Empty Bounds:** If $min > max$ after flooring (e.g., due to epsilon or degenerate AABB), the loop condition fails immediately and the function returns false [S3, unofficial].
- **Performance:** This method is brute-force and checks every voxel in the bounding box, making it slower for large boxes or sparse worlds [S1, S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(V)$, where $V$ is the number of voxels in the AABB's bounding box [G]. In the worst case, this is proportional to the volume of the AABB in voxel units [S1, S3, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary space, assuming direct access to the voxel grid [G].
- **Strengths:** Simple to implement; robust against floating-point errors with epsilon tuning [S3, unofficial]; works well for small objects or dense voxel grids [S1, S4, unofficial].
- **Limitations:** Inefficient for large bounding boxes or sparse worlds, as it checks empty space [S1, S3, unofficial].
- **When to Use:** Small character/player collision detection in voxel games [S1, S4, unofficial]; sprite-to-sprite collision in voxel-based systems [S1, unofficial].
- **When Not to Use:** Large-scale terrain collision; sparse voxel clouds; when performance is critical and spatial acceleration structures are available [G].

## Background
AABB Voxel Intersection is a standard technique in voxel engine development, originating from early voxel games and sandbox titles where collision detection needed to be simple and reliable [S1, S2, S3, S4, unofficial]. It is implemented in the cited repositories [S1, S2, S3, S4, unofficial]. The method is often referred to as "getCollisions" or "voxel grid collision check" in community codebases [S2, S4, unofficial].

## Sources
[S1] JamesRandall/SimpleVoxelEngine, https://github.com/JamesRandall/SimpleVoxelEngine, fetched 2026-10-26 (unofficial)
[S2] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S3] Linirby/HelloVoxel, https://github.com/Linirby/HelloVoxel, fetched 2026-10-27 (unofficial)
[S4] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
