# Brickmap SDF Volume Rendering

Also called: CSG SDF Raymarching, SDF-based volume algorithm

## Overview
Brickmap SDF Volume Rendering is a technique that represents 3D scenes as Constructive Solid Geometry (CSG) trees of Signed Distance Function (SDF) primitives, evaluates the resulting distance field on the CPU, compresses it into a sparse Brickmap structure, and raymarches through it on the GPU [S1, unofficial]. It differs from direct GPU CSG evaluation by moving the expensive tree traversal and branching logic to the CPU, thereby avoiding GPU thread divergence, and from dense volume rendering by using spatial compression to reduce memory footprint by 10-100x [S1, unofficial].

## How it works
**Inputs:** A CSG tree composed of SDF primitives (e.g., cylinders, boxes) and boolean operations (union, intersection, difference) [S1, unofficial].
**Outputs:** A rendered image via GPU raymarching through the compressed Brickmap [S1, unofficial].

**Data Structures:**
The Brickmap consists of four dynamic arrays storing $n_{\text{used}}$ elements out of $n_{\text{available}}$ slots [S1, unofficial]:
1. **Brick Indices:** A 3D grid of indices into the distance array, allocated as $73^3 \times 4$ bytes [S1, unofficial].
2. **Distance Bricks:** Sparse storage of distance values, each brick is $8^3$ voxels, stored as 1 byte per voxel [S1, unofficial]. Total size depends on surface area, e.g., 14,716 bricks used out of 19,683 available [S1, unofficial].
3. **Color Index Remapping:** An array mapping distance brick indices to color bricks, sized $14,716 \times 4$ bytes (one index per distance brick) [S1, unofficial].
4. **Color Bricks:** Sparse storage of RGB color data, each brick is $8^3$ voxels, stored as 3 bytes per voxel [S1, unofficial]. Total size depends on color variation, e.g., 2,312 bricks used out of 2,744 available [S1, unofficial].

**Numbered Steps:**
1. **CSG Tree Construction:** Define the scene geometry using SDF primitives and boolean operations [S1, unofficial].
2. **CPU Distance Field Evaluation:** Evaluate the CSG tree on the CPU to generate a 3D distance field array [S1, unofficial].
3. **Brickmap Compression:** Divide the $512^3$ grid into $8^3$ voxel bricks [S1, unofficial]. Identify non-empty bricks (those containing surface data) [S1, unofficial]. Store only these bricks in the sparse arrays, maintaining a mapping via the Brick Indices array [S1, unofficial]. Compress color data similarly, using the Color Index Remapping array to link distance bricks to their corresponding color bricks [S1, unofficial].
4. **GPU Raymarching:** Launch a raymarcher on the GPU. For each ray, traverse the Brickmap. Sample the distance value from the Distance Bricks. Sample the color from the Color Bricks using the remapping index. Perform raymarching steps using the sampled distance and color [S1, unofficial].

**Formulas:**
*   Dense memory: $M_{\text{dense}} = N^3 \times B_d + N^3 \times B_c$, where $N=512$, $B_d=2$ bytes, $B_c=3$ bytes [S1, unofficial].
*   Brickmap memory: $M_{\text{brick}} = N_b^3 \times B_i + N_{d,\text{used}} \times (V_b \times B_{d,\text{brick}}) + N_{d,\text{used}} \times B_r + N_{c,\text{used}} \times (V_b \times B_{c,\text{brick}})$, where $N_b=73$, $B_i=4$ bytes, $V_b=8^3$, $B_{d,\text{brick}}=1$ byte, $B_r=4$ bytes, $B_{c,\text{brick}}=3$ bytes [S1, unofficial].
*   Compression ratio: $R = M_{\text{dense}} / M_{\text{brick}} \approx 10\text{--}100$ [S1, unofficial].

**Parameters:**
*   **Grid Resolution:** $512^3$ effective grid [S1, unofficial].
*   **Bounding Box:** $[-1, 1]^3$ [S1, unofficial].
*   **Brick Dimensions:** $8^3$ voxels per brick [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **GPU Branching:** Direct GPU computation of CSG operations causes high branching overhead due to decoding operation types (e.g., `if (operation == op_translation)`) and evaluating multiple operations per raymarch step [S1, unofficial].
*   **Precision:** The distance field is quantized to 1 byte per voxel, which may introduce reconstruction error [S1, unofficial].
*   **Empty Space:** Efficiently skipping empty bricks is critical for performance; the Brickmap structure supports this by only storing non-empty bricks [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
EPSILON = 1e-3
BACKGROUND_COLOR = (0.0, 0.0, 0.0)
MAX_STEPS = 100

def build_brickmap(csg_tree, grid_res=512, brick_size=8, bbox_min=-1.0, bbox_max=1.0):
    voxel_size = (bbox_max - bbox_min) / grid_res
    brick_size_world = brick_size * voxel_size
    bricks_per_dim = grid_res // brick_size

    brick_indices = []
    distance_bricks = []
    color_indices = []
    color_bricks = []

    for z in range(bricks_per_dim):
        for y in range(bricks_per_dim):
            for x in range(bricks_per_dim):
                # Compute brick bounds in world space
                bx = bbox_min + x * brick_size_world
                by = bbox_min + y * brick_size_world
                bz = bbox_min + z * brick_size_world
                brick_min = (bx, by, bz)
                brick_max = (bx + brick_size_world, by + brick_size_world, bz + brick_size_world)

                # Evaluate SDF for all voxels in this brick on CPU
                distance_data = evaluate_csg_on_brick(csg_tree, brick_min, brick_max, brick_size)

                if is_non_empty(distance_data):
                    dist_idx = len(distance_bricks)
                    distance_bricks.append(distance_data)
                    brick_indices.append(dist_idx)

                    color_data = evaluate_color_on_brick(csg_tree, brick_min, brick_max, brick_size)
                    col_idx = len(color_bricks)
                    color_bricks.append(color_data)
                    color_indices.append(col_idx)

    return {
        "brick_indices": brick_indices,
        "distance_bricks": distance_bricks,
        "color_indices": color_indices,
        "color_bricks": color_bricks,
        "bricks_per_dim": bricks_per_dim,
        "voxel_size": voxel_size,
        "brick_size_world": brick_size_world,
        "bbox_min": bbox_min
    }

def world_to_brick_coords(pos, bricks_per_dim, brick_size_world, bbox_min):
    bx = int((pos[0] - bbox_min) / brick_size_world)
    by = int((pos[1] - bbox_min) / brick_size_world)
    bz = int((pos[2] - bbox_min) / brick_size_world)
    return (bx, by, bz)

def lookup_brick_index(brick_coords, brick_indices, bricks_per_dim):
    x, y, z = brick_coords
    if 0 <= x < bricks_per_dim and 0 <= y < bricks_per_dim and 0 <= z < bricks_per_dim:
        flat_idx = x + y * bricks_per_dim + z * bricks_per_dim * bricks_per_dim
        if flat_idx < len(brick_indices):
            return brick_indices[flat_idx]
    return None

def world_to_local_brick_coords(pos, brick_coords, brick_size_world, bbox_min):
    x = (pos[0] - (bbox_min + brick_coords[0] * brick_size_world)) / brick_size_world
    y = (pos[1] - (bbox_min + brick_coords[1] * brick_size_world)) / brick_size_world
    z = (pos[2] - (bbox_min + brick_coords[2] * brick_size_world)) / brick_size_world
    return (x, y, z)

def sample_distance(brick_idx, local_pos, distance_bricks):
    ix = int(local_pos[0] * 7)
    iy = int(local_pos[1] * 7)
    iz = int(local_pos[2] * 7)
    ix = max(0, min(7, ix))
    iy = max(0, min(7, iy))
    iz = max(0, min(7, iz))
    return distance_bricks[brick_idx][iz * 64 + iy * 8 + ix]

def sample_color(brick_idx, local_pos, color_bricks):
    ix = int(local_pos[0] * 7)
    iy = int(local_pos[1] * 7)
    iz = int(local_pos[2] * 7)
    ix = max(0, min(7, ix))
    iy = max(0, min(7, iy))
    iz = max(0, min(7, iz))
    return color_bricks[brick_idx][iz * 64 + iy * 8 + ix]

def evaluate_csg_on_brick(csg_tree, brick_min, brick_max, brick_size):
    # CPU-side CSG tree traversal and SDF evaluation per voxel [G]
    return [0.5] * (brick_size ** 3)

def is_non_empty(distance_data):
    return any(d < 0.1 for d in distance_data)

def evaluate_color_on_brick(csg_tree, brick_min, brick_max, brick_size):
    # CPU-side color assignment per voxel [G]
    return [(0.5, 0.5, 0.5)] * (brick_size ** 3)

def raymarch_brickmap(ray_origin, ray_direction, brickmap_data):
    t = 0.0
    for _ in range(MAX_STEPS):
        pos = (ray_origin[0] + ray_direction[0] * t,
               ray_origin[1] + ray_direction[1] * t,
               ray_origin[2] + ray_direction[2] * t)

        brick_coords = world_to_brick_coords(pos,
                                             brickmap_data["bricks_per_dim"],
                                             brickmap_data["brick_size_world"],
                                             brickmap_data["bbox_min"])

        dist_brick_idx = lookup_brick_index(brick_coords,
                                            brickmap_data["brick_indices"],
                                            brickmap_data["bricks_per_dim"])

        if dist_brick_idx is None:
            t += 0.1 # Fixed step for empty space [G]
            continue

        local_pos = world_to_local_brick_coords(pos, brick_coords,
                                                brickmap_data["brick_size_world"],
                                                brickmap_data["bbox_min"])
        distance = sample_distance(dist_brick_idx, local_pos, brickmap_data["distance_bricks"])
        color_idx = brickmap_data["color_indices"][dist_brick_idx]
        color = sample_color(color_idx, local_pos, brickmap_data["color_bricks"])

        if distance < EPSILON:
            return color, t

        t += distance

    return BACKGROUND_COLOR, t
```

## Operating characteristics
*   **Memory Usage:** For a $512^3$ grid, a dense array requires 640MB (256MB for distance, 384MB for RGB). The Brickmap reduces this to ~13.2MB (1.5MB indices, 7.6MB distances, 0.06MB color remapping, 4.0MB colors) [S1, unofficial].
*   **Performance:** CPU generation time for the example scene was 19.3s unoptimized, reduced to 0.28s with optimizations (skipping empty regions and irrelevant nodes) [S1, unofficial].
*   **Compression Ratio:** Typically achieves 10-100x compression [S1, unofficial].
*   **Strengths:** Faster and higher quality on the GPU than direct GPU CSG evaluation or uncompressed dense arrays [S1, unofficial].
*   **Limitations:** Requires CPU pre-processing; dynamic updates may be expensive if the entire field is regenerated [S1, unofficial].

## Background
The method was inspired by a gamedev YouTube video and uses shape functions and CSG operations derived from Inigo Quilez's articles on 3D signed distance functions [S1, unofficial]. It was implemented in Makie.jl (Julia) as `csgplot` with `Brickmap` compression [S1, unofficial].

## Sources
[S1] constructive solid geometry / SDF based volume algorithm, https://github.com/MakieOrg/Makie.jl/pull/5516, fetched 2026-10-26 (unofficial)
