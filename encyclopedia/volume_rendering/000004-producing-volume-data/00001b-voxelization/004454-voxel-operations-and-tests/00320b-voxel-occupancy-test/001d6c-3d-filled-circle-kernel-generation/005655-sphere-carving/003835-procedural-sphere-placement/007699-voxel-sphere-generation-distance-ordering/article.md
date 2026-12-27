# Voxel Sphere Generation & Distance Ordering

Also called: Bubble Generation, Voxel Sphere Carving

## Overview
This method generates a sparse, distance-ordered set of voxels representing a sphere by carving voids into a background field, building on [Procedural Sphere Placement](8171-procedural-sphere-placement.md) [S1, unofficial]. It filters generated voxels via raycasting against scene geometry and organizes the remaining voxels into a sorted dictionary keyed by their distance from the center [S1, unofficial].

## How it works
**Inputs:**
- `m_center`: World-space center of the sphere [S1, unofficial].
- `m_maxRadius`: Maximum radius of the sphere in world units [S1, unofficial].
- `m_voxelScale`: Size of each voxel in world units [S1, unofficial].
- `VoxelResolution`: Resolution of the target grid [S1, unofficial].
- `GlobalBounds`: Bounds of the scene/grid [S1, unofficial].

**Outputs:**
- `VoxelsGrid`: A 1D `float[]` array of size $VoxelResolution.x \times VoxelResolution.y \times VoxelResolution.z$, storing `VoxelDistance` at computed grid indices [S1, unofficial].
- `m_orderedVoxels`: A `SortedDictionary<float, List<Voxel>>` mapping distance order to lists of voxels [S1, unofficial].
- `m_voxelsCache`: A `Dictionary<Vector3, Voxel>` for fast lookup of existing voxels [S1, unofficial].

**Data Structures:**
- `Voxel` struct:
  - `LocalPosition`: `Vector3` (local to sphere center) [S1, unofficial].
  - `VoxelDistance`: `float` (Euclidean distance from center) [S1, unofficial].
  - `Order`: `float` (used for sorting/animation timing) [S1, unofficial].

**Parameters:**
- `m_growthTime`: Duration of the growth animation in seconds [S1, unofficial].

**Algorithm Steps:**

1. **Calculate Integer Radius:**
   Compute the integer radius $r$ in voxels:
   $$ r = \text{round}\left(\frac{m\_maxRadius}{m\_voxelScale}\right) $$
   [S1, unofficial]

2. **Generate Octant Voxels:**
   Iterate $tx, ty, tz$ from $0$ to $r-1$ [S1, unofficial].
   Compute distance:
   $$ d = \sqrt{tx^2 + ty^2 + tz^2} $$
   [S1, unofficial]
   If $d < r$, process the voxel at $(tx, ty, tz)$ with distance $d$ [S1, unofficial].

3. **Mirror to Full Sphere:**
   For each valid voxel in the first octant, generate symmetric counterparts to fill all 8 octants [S1, unofficial]. The source specifies mirroring rules: if $tx \neq 0$, add $(-tx, ty, tz)$; if $ty \neq 0$, add $(tx, -ty, tz)$; if $tz \neq 0$, add $(tx, ty, -tz)$; and combine sign flips for non-zero axes to cover all octants [S1, unofficial].

4. **Raycast Filtering:**
   For each generated voxel at local position `v.LocalPosition`:
   - Cast a ray from `m_center + Vector3.up * 0.1f` along `v.LocalPosition` [S1, unofficial].
   - Discard the voxel if the ray hits any geometry [S1, unofficial].
   - Add valid voxels to `m_voxelsCache` and `m_orderedVoxels` [S1, unofficial].
   - Key `m_orderedVoxels` by `Order = VoxelDistance` [S1, unofficial].
   - Track `maxRadius` and `outLayerVoxels` (voxels on the boundary) [S1, unofficial].

5. **Connectivity Expansion:**
   While `deleted > 0`:
   - Iterate `outLayerVoxels` [S1, unofficial].
   - For each, get 6 neighbors via `GetConnectedVoxels` [S1, unofficial].
   - For each neighbor, check if not in cache and `!Physics.CheckBox(center + neighbor.pos + up*0.1f, scale*0.5)` [S1, unofficial].
   - If valid, set `VoxelDistance = parent.VoxelDistance + 1`, `Order = order`, add to cache/ordered dict, decrement `deleted`, increment `order` [S1, unofficial].
   - Update `maxRadius` [S1, unofficial].
   - Break if `deleted == 0` or no connections found [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_sphere(m_center, m_max_radius, m_voxel_scale, voxel_resolution, scene_aabbs):
    r = round(m_max_radius / m_voxel_scale)
    voxels_cache = {}
    ordered_voxels = {}
    out_layer_voxels = []
    deleted = 0

    # Step 2 & 3: Generate and Mirror
    for tx in range(r):
        for ty in range(r):
            for tz in range(r):
                dist = (tx**2 + ty**2 + tz**2)**0.5
                if dist < r:
                    # Generate all 8 octants by flipping signs of non-zero axes
                    octants = [(tx, ty, tz)]
                    if tx != 0: octants.append((-tx, ty, tz))
                    if ty != 0: octants.append((tx, -ty, tz))
                    if tz != 0: octants.append((tx, ty, -tz))
                    if tx != 0 and ty != 0: octants.append((-tx, -ty, tz))
                    if tx != 0 and tz != 0: octants.append((-tx, ty, -tz))
                    if ty != 0 and tz != 0: octants.append((tx, -ty, -tz))
                    if tx != 0 and ty != 0 and tz != 0: octants.append((-tx, -ty, -tz))

                    for ox, oy, oz in octants:
                        local_pos = (ox * m_voxel_scale, oy * m_voxel_scale, oz * m_voxel_scale)
                        if local_pos in voxels_cache:
                            continue

                        # Step 4: Raycast Filtering
                        ray_origin = (m_center[0], m_center[1] + 0.1 * m_voxel_scale, m_center[2])
                        ray_dir = normalize(local_pos)
                        if not ray_hits_geometry(ray_origin, ray_dir, scene_aabbs):
                            voxel = Voxel(local_pos, dist, dist)
                            voxels_cache[local_pos] = voxel
                            ordered_voxels.setdefault(dist, []).append(voxel)
                            out_layer_voxels.append(voxel)
                            deleted += 1

    # Step 5: Connectivity Expansion
    while deleted > 0:
        current_layer = out_layer_voxels
        out_layer_voxels = []
        for voxel in current_layer:
            neighbors = get_6_neighbors(voxel.local_pos, m_voxel_scale)
            for n_pos in neighbors:
                if n_pos not in voxels_cache:
                    box_center = (n_pos[0] + m_center[0], n_pos[1] + m_center[1] + 0.1 * m_voxel_scale, n_pos[2] + m_center[2])
                    box_size = (m_voxel_scale, m_voxel_scale, m_voxel_scale)
                    if not box_overlaps_geometry(box_center, box_size, scene_aabbs):
                        new_voxel = Voxel(n_pos, voxel.voxel_distance + 1, voxel.order + 1)
                        voxels_cache[n_pos] = new_voxel
                        ordered_voxels.setdefault(new_voxel.order, []).append(new_voxel)
                        out_layer_voxels.append(new_voxel)
                        deleted -= 1
            if deleted == 0:
                break
        if not out_layer_voxels:
            break

    # Populate VoxelsGrid
    voxels_grid = [0.0] * (voxel_resolution[0] * voxel_resolution[1] * voxel_resolution[2])
    for pos, voxel in voxels_cache.items():
        grid_idx = local_to_grid_index(pos, voxel_resolution, m_voxel_scale)
        voxels_grid[grid_idx] = voxel.voxel_distance

    return voxels_grid, ordered_voxels, voxels_cache

class Voxel:
    def __init__(self, local_pos, voxel_distance, order):
        self.local_pos = local_pos
        self.voxel_distance = voxel_distance
        self.order = order

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0, 0, 0)

def get_6_neighbors(pos, scale):
    return [(pos[0]+scale, pos[1], pos[2]), (pos[0]-scale, pos[1], pos[2]),
            (pos[0], pos[1]+scale, pos[2]), (pos[0], pos[1]-scale, pos[2]),
            (pos[0], pos[1], pos[2]+scale), (pos[0], pos[1], pos[2]-scale)]

def local_to_grid_index(pos, res, scale):
    ix = int(pos[0] / scale)
    iy = int(pos[1] / scale)
    iz = int(pos[2] / scale)
    return ix * res[1] * res[2] + iy * res[2] + iz

def ray_hits_geometry(origin, direction, aabbs):
    # Standard ray-AABB intersection check [G]
    for (c, s) in aabbs:
        tmin = (c[0]-s[0]-origin[0])/direction[0] if direction[0]!=0 else float('inf')
        tmax = (c[0]+s[0]-origin[0])/direction[0] if direction[0]!=0 else float('inf')
        if tmin > tmax: tmin, tmax = tmax, tmin
        tymin = (c[1]-s[1]-origin[1])/direction[1] if direction[1]!=0 else float('inf')
        tymax = (c[1]+s[1]-origin[1])/direction[1] if direction[1]!=0 else float('inf')
        if tymin > tymax: tymin, tymax = tymax, tymin
        if tmin > tymax or tymin > tmax: continue
        tmin = max(tmin, tymin)
        tmax = min(tmax, tymax)
        tzmin = (c[2]-s[2]-origin[2])/direction[2] if direction[2]!=0 else float('inf')
        tzmax = (c[2]+s[2]-origin[2])/direction[2] if direction[2]!=0 else float('inf')
        if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
        if tmin > tzmax or tzmin > tmax: continue
        if tmin >= 0: return True
    return False

def box_overlaps_geometry(center, size, aabbs):
    # Standard AABB-AABB overlap check [G]
    for (c, s) in aabbs:
        if abs(center[0]-c[0]) < size[0]+s[0] and abs(center[1]-c[1]) < size[1]+s[1] and abs(center[2]-c[2]) < size[2]+s[2]:
            return True
    return False
```

## Operating characteristics
- **Time Complexity:** $O(r^3)$ for generation, where $r$ is the integer radius in voxels [G]. Raycasting adds a cost proportional to the number of surface voxels [G].
- **Memory Complexity:** $O(N)$ where $N$ is the number of valid voxels after filtering [G]. The `VoxelsGrid` is $O(VoxelResolution^3)$ but sparse in usage [S1, unofficial].
- **Strengths:** Explicit distance ordering allows for animated growth or ordered rendering [S1, unofficial]. Raycasting ensures geometric accuracy against scene obstacles [S1, unofficial].
- **Limitations:** Raycasting is expensive for large spheres [G]. The method relies on engine-specific physics queries (`Physics.Raycast`, `Physics.CheckBox`), limiting direct portability [S1, unofficial].
- **When to use:** When dynamic, obstacle-aware voxel spheres are needed for effects like smoke or bubbles [S1, unofficial].
- **When not to use:** For static, high-resolution volumes where performance is critical and geometric accuracy against dynamic obstacles is not required [G].

## Background
This method originates from the "VolumetricSmoke" project by Voltonik, an unofficial implementation of voxel-based smoke rendering in Unity [S1, unofficial]. It is part of a pipeline that includes procedural sphere placement and raymarching [S1, unofficial]. The technique is designed for real-time visual effects in game engines [S1, unofficial].

## Sources
[S1] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
