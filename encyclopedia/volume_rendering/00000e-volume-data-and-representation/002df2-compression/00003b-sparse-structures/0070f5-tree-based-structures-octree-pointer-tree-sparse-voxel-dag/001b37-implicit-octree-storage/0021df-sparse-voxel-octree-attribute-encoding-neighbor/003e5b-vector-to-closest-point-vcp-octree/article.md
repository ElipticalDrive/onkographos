# Vector to Closest Point (VCP) Octree

Also called: VCP Octree, VCP grid, Vector-to-Closest-Point (VCP) Representation, hierarchical VCP grid

## Overview
The Vector to Closest Point (VCP) Octree is a hierarchical sparse data structure for surface ray-casting that stores a vector field pointing to the closest point on the original geometry at each grid point, rather than a scalar distance [S1, S2, unofficial]. It solves the problem of block artifacts and loss of sharp features in standard scalar voxel octrees by encoding directionality, allowing for smooth surface approximation and normal derivation via interpolation [S1, S2, unofficial]. It sets itself apart from its parent [Sparse Voxel Octree Attribute Encoding (Neighbor)](2641-sparse-voxel-octree-attribute-encoding-neighbor.md) by using geometric vectors to the surface rather than attribute deltas, and from standard Signed Distance Fields (SDFs) by storing explicit direction information which prevents feature blurring during linear interpolation [S1, S2, unofficial].

## How it works
**Inputs:** A polygon mesh or implicit surface definition; a global uniform Cartesian grid resolution; a narrow band threshold $\varepsilon$ [S1, S2, unofficial].
**Outputs:** A hierarchical octree structure where nodes contain either VCP vectors or scalar distance values [S1, S2, unofficial].

**Data Structures:**
The space is discretized via a uniform Cartesian grid [S1, unofficial]. The structure uses blocks of $2^3 = 8$ cubical cells [S1, S2, unofficial].
1.  **Non-Empty Blocks:** Blocks overlapping the narrow $\varepsilon$-band around the surface store VCP vectors at their grid points (cell corners) [S1, unofficial]. Each grid point stores a 3D vector $\vec{v} = (x, y, z)$ pointing to the closest point on the original geometry [S1, S2, unofficial].
2.  **Empty Blocks:** Blocks not overlapping the surface band store a single scalar value representing the minimum distance from any vertex of the block to the surface [S1, unofficial].

**Compression and Storage:**
To mitigate the high memory cost of storing 8 vectors per voxel (compared to 8 scalars for a scalar field), the following optimizations are applied [S2, unofficial]:
1.  **Vector Compression:** Each VCP vector is compressed into a single 32-bit integer by converting it into two spherical angles and a radius [S2, unofficial].
2.  **Neighbor Sharing:** VCP vectors are shared between up to eight neighboring grid cells and stored in memory as a sparse 3D texture [S2, unofficial].

**Ray-Casting Algorithm:**
1.  **Traversal:** Cast a ray through the octree [S1, unofficial].
2.  **Step Size Determination:** If the ray hits an **Empty Block**, the step size is set to the stored scalar minimum distance [S1, unofficial]. If the ray hits a **Non-Empty Block**, the VCP vectors at the block's vertices are interpolated to estimate the VCP vector $\vec{v}_{interp}$ at the current ray position, and the step size is the magnitude $|\vec{v}_{interp}|$ [S1, unofficial].
3.  **Intersection Check:** If the current step size (or interpolated vector magnitude) is less than the threshold $\varepsilon$, a surface intersection is assumed [S1, unofficial].
4.  **Refinement:** The exact intersection point is found by linearly interpolating the parameter $t$ between the current and previous sampling points where the distance is exactly $\varepsilon$ [S1, unofficial].
5.  **Normal Computation:** The surface normal is derived from the interpolated VCP vector, as the VCP vector is always perpendicular to the surface [S1, unofficial].

**Simplification (Merging):**
To reduce tree depth and memory usage, child nodes with surface data can be merged into a parent node if the interpolation error is low [S2, unofficial]:
1.  Compare the exact VCP vectors stored in non-empty leaf cells with the VCP vectors interpolated from the single parent cell [S2, unofficial].
2.  Compute the Euclidean distance between the original vectors and their interpolated replacements [S2, unofficial].
3.  If the maximum of these distances is below a predefined threshold, merge the children to a non-empty leaf node at the next level [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cast_vcp_octree(ray_origin, ray_direction, octree, epsilon):
    """
    Casts a ray against a VCP Octree.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray (normalized).
        octree: The hierarchical VCP octree structure.
        epsilon: Threshold distance for surface intersection.
        
    Returns:
        Intersection point or None.
    """
    t = 0.0
    prev_t = 0.0
    prev_vcp_mag = 1e9  # Large finite initial value to avoid division by zero
    max_steps = 10000
    step_count = 0

    while step_count < max_steps:
        current_pos = ray_origin + ray_direction * t
        block = octree.find_block_at(current_pos)
        if block is None:
            break

        if block.is_empty:
            step_size = block.scalar_min_distance
            vcp_mag = step_size
        else:
            vcp_vectors = block.get_vertex_vcp_vectors()
            # block.origin is the world-space coordinate of the block's first cell
            # block.cell_size is the side length of a single cell
            local_pos = (current_pos - block.origin) / block.cell_size
            # Clamp to [0, 1] to handle boundary/precision cases
            local_pos = [max(0.0, min(1.0, c)) for c in local_pos]
            interpolated_vcp = interpolate_vcp(vcp_vectors, local_pos)
            vcp_mag = length(interpolated_vcp)
            step_size = vcp_mag

        if vcp_mag < epsilon:
            # Interpolate t where vcp_mag == epsilon
            denom = vcp_mag - prev_vcp_mag
            if abs(denom) < 1e-8:
                t_hit = t
            else:
                t_hit = prev_t + (t - prev_t) * (epsilon - prev_vcp_mag) / denom
            return ray_origin + ray_direction * t_hit

        prev_t = t
        prev_vcp_mag = vcp_mag
        t += step_size
        step_count += 1

    return None

def interpolate_vcp(vectors, local_pos):
    """
    Trilinearly interpolates VCP vectors from 8 vertices.
    vectors: list of 8 3D vectors at block corners (indices 0..7 map to x,y,z bits).
    local_pos: 3D vector in [0, 1]^3 relative to block origin.
    """
    x, y, z = local_pos
    def lerp(a, b, t):
        return a + t * (b - a)
    
    def trilinear(v0, v1, v2, v3, v4, v5, v6, v7, x, y, z):
        c0 = lerp(v0, v1, x)
        c1 = lerp(v2, v3, x)
        c2 = lerp(v4, v5, x)
        c3 = lerp(v6, v7, x)
        c01 = lerp(c0, c1, y)
        c23 = lerp(c2, c3, y)
        return lerp(c01, c23, z)

    return (trilinear(vectors[0].x, vectors[1].x, vectors[2].x, vectors[3].x,
                      vectors[4].x, vectors[5].x, vectors[6].x, vectors[7].x, x, y, z),
            trilinear(vectors[0].y, vectors[1].y, vectors[2].y, vectors[3].y,
                      vectors[4].y, vectors[5].y, vectors[6].y, vectors[7].y, x, y, z),
            trilinear(vectors[0].z, vectors[1].z, vectors[2].z, vectors[3].z,
                      vectors[4].z, vectors[5].z, vectors[6].z, vectors[7].z, x, y, z))
```

## Subtopics

### [VCP Interpolation Scheme](10076-vcp-interpolation-scheme.md)
A method for estimating the VCP vector at an arbitrary query point within a grid cell by combining trilinear interpolation and plane-based projection to avoid zero vectors and preserve sharp boundaries.

### [VCP Octree Construction](10082-vcp-octree-construction.md)
A method for building the hierarchical octree from a VCP grid, using bottom-up hierarchy and dynamic subvolume loading to store VCP information only near the surface, reducing memory traffic.

## Operating characteristics
**Time Complexity:** Ray-casting time is reduced due to the significantly shallower tree hierarchy compared to standard voxel octrees, lowering traversal costs [S1, unofficial]. Step sizes are adaptive, allowing larger steps in empty space [S1, S2, unofficial].
**Memory Complexity:** Higher per-voxel memory than scalar fields (8 vectors vs 8 scalars), but overall memory is lower due to the shallower tree and sparse storage of only the $\varepsilon$-band [S1, S2, unofficial]. Compression to 32-bit integers and neighbor sharing further reduces memory footprint [S2, unofficial].
**Strengths:** High-quality rendering of high-resolution surface models; smooth normals via interpolation; ability to render smooth surfaces at arbitrary zoom levels; reduced block artifacts compared to scalar voxels [S1, unofficial].
**Limitations:** Higher memory usage per cell than scalar fields; requires careful tuning of $\varepsilon$; interpolation artifacts if not handled by specialized schemes (e.g., VCP Interpolation Scheme) [S1, S2, unofficial].
**When to use:** When high-quality, smooth surface rendering is required from a polygon mesh, especially at high zoom levels, and memory can be optimized via sparsity and compression [S1, S2, unofficial].
**When not to use:** When memory is extremely constrained and scalar fields are sufficient, or when sharp feature preservation is critical without using specialized interpolation schemes [S1, S2, unofficial].

## Background
The VCP Octree was introduced as an improvement over voxel-based ray-casting to overcome block artifacts at high zoom levels [S1, unofficial]. It builds on the idea that storing a vector field (direction and distance) allows for smoother surface approximation than scalar distance fields [S2, unofficial]. The method was further explored in student theses [S2, unofficial] focusing on simplification and compression techniques for sparse voxel octrees using VCP representations [S2, unofficial].

## Sources
[S1] Vector-to-Closest-Point Octree for Surface Ray-Casting, https://doi.org/10.2312/vmv.20151259, fetched 2026-10-26 (unofficial)
[S2] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
