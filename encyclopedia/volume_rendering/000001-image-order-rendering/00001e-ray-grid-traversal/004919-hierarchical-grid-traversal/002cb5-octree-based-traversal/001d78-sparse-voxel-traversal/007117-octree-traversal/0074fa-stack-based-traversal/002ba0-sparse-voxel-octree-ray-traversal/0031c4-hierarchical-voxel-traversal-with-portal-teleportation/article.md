# Hierarchical Voxel Traversal with Portal Teleportation

Also called: Ray Marching through Octree, Voxel Ray Tracing

## Overview
A ray traversal algorithm that navigates a hierarchical voxel structure (octree) to find surface intersections, supporting teleportation through portals defined in the voxel data [S1, unofficial]. It extends standard sparse voxel traversal by integrating portal logic directly into the step loop, allowing rays to jump between disconnected spatial regions [S1, unofficial]. Unlike standard traversal which terminates at the first hit or empty space, this method maintains a transformation matrix to track the ray's orientation relative to the portal pair, enabling seamless visual continuity across non-adjacent volumes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin `r.pos` and direction `r.dir` in world space; voxel grid parameters (`voxel_uniforms.texture_size`, `VOXELS_PER_METER`); portal definitions (position, normal, transformation matrix); physics distance limit; material flags [S1, unofficial].
*   **Output:** `HitInfo` struct containing hit status, voxel data, material index, world-space position, reprojection position, surface normal, portal transformation matrix, and step count [S1, unofficial]. Returns a miss if the ray exits bounds or exceeds the physics distance [S1, unofficial].

**Data Structures:**
*   **Voxel Data:** A 32-bit integer where the lower 8 bits (`data & 0xFF`) store the material index, and bits 8-31 store flags [S1, unofficial].
*   **Portal Structure:** Contains `position` (world space), `normal` (world space), and `transformation` (4x4 matrix mapping portal A space to portal B space) [S1, unofficial].
*   **Traversal State:** `tcpotr` (current position in voxel space), `steps` (counter), `normal` (surface normal), `portal_mat` (accumulated portal transformation) [S1, unofficial].

**Parameters:**
*   `VOXELS_PER_METER`: World-to-voxel scale factor [S1, unofficial].
*   `physics_distance`: Maximum traversal distance in world units [S1, unofficial].
*   `flags`: Bitmask for material filtering [S1, unofficial].
*   `should_portal_skip`: Boolean flag indicating if the current voxel is a portal entry/exit [S1, unofficial].

**Step-by-Step Method:**

1.  **Scale Conversion:** Compute world-to-render (`wtr`) and render-to-world (`rtw`) scales:
    $$ wtr = \frac{VOXELS\_PER\_METER \times 2.0}{texture\_size} $$
    $$ rtw = \frac{texture\_size}{VOXELS\_PER\_METER \times 2.0} $$
    [S1, unofficial]

2.  **Ray Initialization:** Convert ray origin to voxel space:
    $$ pos = r.pos \times wtr $$
    Handle zero-direction rays by adding epsilon:
    $$ dir\_mask = (r.dir == vec3(0.0)) $$
    $$ dir = r.dir + dir\_mask \times 0.000001 $$
    [S1, unofficial]

3.  **Bounding Box Check:** If `pos` is out of bounds, compute distance to octree bounding box $[-1, 1]^3$ using `ray_box_dist`. If distance is 0, return miss or intersect scene. Otherwise, advance ray:
    $$ pos = pos + dir \times dist $$
    $$ distance = distance + dist $$
    [S1, unofficial]

4.  **State Setup:** Initialize traversal state:
    $$ r\_sign = sign(dir) $$
    $$ tcpotr = pos $$
    $$ steps = 0 $$
    $$ normal = trunc(pos \times 1.00001) $$
    [S1, unofficial]

5.  **Traversal Loop:** Iterate while `steps < 1000`:
    a.  **Fetch Voxel:** Retrieve voxel data at `tcpotr` using `get_value(tcpotr)` [S1, unofficial].
    b.  **Hit Check:** If `(voxel.data & 0xFF) != 0` AND `!should_portal_skip` AND `((voxel.data >> 8) & flags) > 0` (or `flags == 0`), break loop [S1, unofficial].
    c.  **Step Size:** Compute voxel size:
        $$ voxel\_size = \frac{2.0}{voxel.grid\_size} $$
        Compute exit times for each axis:
        $$ t\_max = \frac{voxel.pos - pos + r\_sign \times \frac{voxel\_size}{2.0}}{dir} $$
        [S1, unofficial]
    d.  **Normal Determination:** Identify the first axis hit:
        $$ mask = (t\_max.xyz \le min(t\_max.yzx, t\_max.zxy)) $$
        $$ normal = mask \times -r\_sign $$
        [S1, unofficial]
    e.  **Advance Ray:**
        $$ t\_current = min(t\_max.x, min(t\_max.y, t\_max.z)) $$
        $$ tcpotr = pos + dir \times t\_current - normal \times 0.000002 $$
        $$ reprojection\_pos = r.pos + (t\_current + distance) \times r.dir \times rtw $$
        [S1, unofficial]
    f.  **Portal Teleportation:** If `should_portal_skip` is true:
        i.  Compute intersection with portal plane:
            $$ intersection = ray\_plane(Ray(pos \times rtw, dir), portal.position + portal.normal \times 0.00002, portal.normal) $$
        ii. If `intersection.w != 0.0` AND `intersection.w \times wtr < t_current`:
            $$ pos = (portal.transformation \times vec4(intersection.xyz - portal.normal \times 0.00004, 1.0)).xyz \times wtr $$
            $$ dir = (portal.transformation \times vec4(dir, 0.0)).xyz $$
            $$ r\_sign = sign(dir) $$
            $$ tcpotr = pos $$
            $$ portal\_mat = portal.transformation \times portal\_mat $$
        [S1, unofficial]
    g.  **Physics Limit:** If `t_current + distance > physics_distance \times wtr` AND `physics_distance > 0.0`, return miss [S1, unofficial].
    h.  **Bounds Check:** If `!in_bounds(tcpotr)`, return miss or intersect scene based on `physics_distance` [S1, unofficial].
    i.  **Increment:** `steps = steps + 1`.

6.  **Return Hit:** On loop break, return:
    $$ HitInfo(true, voxel.data, voxel\_uniforms.materials[voxel.data \& 0xFF], tcpotr \times rtw + normal \times 0.0001, reprojection\_pos, normal, portal\_mat, steps) $$
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Any

# Constants and helpers defined per evidence and standard graphics knowledge [G]
VOXELS_PER_METER = 10.0  # Example scale, used in formulas [S1, unofficial]

class HitInfo:
    def __init__(self, hit: bool, data: int, material: Any, position: List[float], reprojection_pos: List[float], normal: List[float], portal_mat: List[List[float]], steps: int):
        self.hit = hit
        self.data = data
        self.material = material
        self.position = position
        self.reprojection_pos = reprojection_pos
        self.normal = normal
        self.portal_mat = portal_mat
        self.steps = steps

def get_value(tcpotr: List[float]) -> dict:
    """Returns voxel data at floor(tcpotr). Returns empty voxel if out of bounds or empty."""
    ix, iy, iz = [int(math.floor(v)) for v in tcpotr]
    # Placeholder for actual voxel grid lookup [G]
    return {"data": 0, "grid_size": 1, "pos": [float(ix), float(iy), float(iz)]}

def should_portal_skip(voxel: dict) -> bool:
    """Returns True if the voxel material corresponds to a portal."""
    # Placeholder for portal material check [G]
    return False

def get_portal_for_voxel(voxel: dict) -> dict:
    """Returns the portal structure associated with this voxel."""
    # Placeholder for portal lookup [G]
    return {"position": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "transformation": identity_matrix()}

def in_bounds(v: List[float]) -> bool:
    return all(-1.0 <= v[i] <= 1.0 for i in range(3))

def ray_box_dist(origin: List[float], dir: List[float], min_b: List[float], max_b: List[float]) -> float:
    t_min = max((min_b[i] - origin[i]) / dir[i] for i in range(3))
    t_max = min((max_b[i] - origin[i]) / dir[i] for i in range(3))
    return max(t_min, 0.0) if t_min <= t_max else -1.0

def ray_plane(origin: List[float], dir: List[float], point: List[float], normal: List[float]) -> dict:
    denom = sum(dir[i] * normal[i] for i in range(3))
    if abs(denom) < 1e-8:
        return {"xyz": [0.0, 0.0, 0.0], "w": 0.0}
    t = sum((point[i] - origin[i]) * normal[i] for i in range(3)) / denom
    hit = [origin[i] + dir[i] * t for i in range(3)]
    return {"xyz": hit, "w": t}

def identity_matrix() -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

def mat_mul_vec4(mat: List[List[float]], vec: List[float]) -> List[float]:
    res = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        res[i] = sum(mat[i][j] * vec[j] for j in range(4))
    return res

def mat_mul_mat(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    res = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            res[i][j] = sum(a[i][k] * b[k][j] for k in range(4))
    return res

def traverse_voxel_portal(ray_origin: List[float], ray_dir: List[float], voxel_uniforms: dict, physics_distance: float, flags: int) -> HitInfo:
    # 1. Scale Conversion
    wtr = (VOXELS_PER_METER * 2.0) / voxel_uniforms["texture_size"]
    rtw = voxel_uniforms["texture_size"] / (VOXELS_PER_METER * 2.0)

    # 2. Ray Initialization
    pos = [ray_origin[i] * wtr for i in range(3)]
    dir_mask = [1.0 if ray_dir[i] == 0.0 else 0.0 for i in range(3)]
    dir = [ray_dir[i] + dir_mask[i] * 0.000001 for i in range(3)]

    # 3. Bounding Box Check [-1, 1]^3
    distance = 0.0
    if not in_bounds(pos):
        dist = ray_box_dist(pos, dir, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        if dist == 0.0:
            return HitInfo(False, 0, None, [0.0]*3, [0.0]*3, [0.0]*3, identity_matrix(), 0)
        pos = [pos[i] + dir[i] * dist for i in range(3)]
        distance = dist
    else:
        distance = 0.0

    # 4. State Setup
    r_sign = [1.0 if dir[i] > 0 else -1.0 if dir[i] < 0 else 0.0 for i in range(3)]
    tcpotr = pos[:]
    steps = 0
    normal = [int(pos[i] * 1.00001) for i in range(3)]
    portal_mat = identity_matrix()

    # 5. Traversal Loop
    while steps < 1000:
        # Fetch voxel data at tcpotr
        voxel = get_value(tcpotr)

        # 5b. Hit Check
        material_id = voxel["data"] & 0xFF
        is_portal = should_portal_skip(voxel)
        voxel_flags = voxel["data"] >> 8

        if material_id != 0 and not is_portal and ((voxel_flags & flags) > 0 or flags == 0):
            break

        # 5c. Step Size
        voxel_size = 2.0 / voxel["grid_size"]
        t_max = [(voxel["pos"][i] - pos[i] + r_sign[i] * (voxel_size / 2.0)) / dir[i] for i in range(3)]

        # 5d. Normal Determination
        mask = []
        for i in range(3):
            mask.append(1.0 if t_max[i] <= min(t_max[(i+1)%3], t_max[(i+2)%3]) else 0.0)
        normal = [mask[i] * -r_sign[i] for i in range(3)]

        # 5e. Advance Ray
        t_current = min(t_max)
        pos_new = [pos[i] + dir[i] * t_current for i in range(3)]
        tcpotr = [pos_new[i] - normal[i] * 0.000002 for i in range(3)]
        reprojection_pos = [ray_origin[i] + (t_current + distance) * ray_dir[i] * rtw for i in range(3)]

        # 5f. Portal Teleportation
        if is_portal:
            portal = get_portal_for_voxel(voxel)
            ray_world_origin = [pos[i] * rtw for i in range(3)]
            plane_pos = [portal["position"][i] + portal["normal"][i] * 0.00002 for i in range(3)]
            intersection = ray_plane(ray_world_origin, dir, plane_pos, portal["normal"])

            if intersection["w"] != 0.0 and intersection["w"] * wtr < t_current:
                hit_point = [intersection["xyz"][i] - portal["normal"][i] * 0.00004 for i in range(3)]
                hit_point_w = hit_point + [1.0]
                transformed = mat_mul_vec4(portal["transformation"], hit_point_w)
                pos = [transformed[i] * wtr for i in range(3)]
                
                dir_w = dir + [0.0]
                transformed_dir = mat_mul_vec4(portal["transformation"], dir_w)
                dir = transformed_dir[:3]
                
                r_sign = [1.0 if dir[i] > 0 else -1.0 if dir[i] < 0 else 0.0 for i in range(3)]
                tcpotr = pos[:]
                portal_mat = mat_mul_mat(portal["transformation"], portal_mat)

        # 5g. Physics Limit
        if t_current + distance > physics_distance * wtr and physics_distance > 0.0:
            return HitInfo(False, 0, None, [0.0]*3, [0.0]*3, [0.0]*3, identity_matrix(), steps)

        # 5h. Bounds Check
        if not in_bounds(tcpotr):
            return HitInfo(False, 0, None, [0.0]*3, [0.0]*3, [0.0]*3, identity_matrix(), steps)

        # 5i. Increment
        steps += 1

    # 6. Return Hit
    return HitInfo(
        True,
        voxel["data"],
        voxel_uniforms["materials"][material_id],
        [tcpotr[i] * rtw + normal[i] * 0.0001 for i in range(3)],
        reprojection_pos,
        normal,
        portal_mat,
        steps
    )
```

**Edge Cases and Pitfalls:**
*   **Zero Direction:** Rays with zero direction must be perturbed by epsilon to avoid division by zero in step size calculation [S1, unofficial].
*   **Portal Precision:** Portal intersection checks use small offsets (`0.00002`, `0.00004`) to avoid self-intersection or precision errors at the portal plane [S1, unofficial].
*   **Step Limit:** The loop is capped at 1000 steps to prevent infinite loops in complex portal configurations or deep octrees [S1, unofficial].
*   **Portal Pairing:** Portals must be defined in pairs with inverse transformations to ensure correct teleportation direction [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(k)$ where $k$ is the number of steps taken, capped at 1000 [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory for traversal state [S1, unofficial].
*   **Strengths:** Supports non-Euclidean spaces via portal teleportation; integrates seamlessly with GPU-based rendering pipelines [S1, unofficial].
*   **Limitations:** Limited by the 1000-step cap; portal logic adds computational overhead per step; requires pre-computed portal transformations [S1, unofficial].
*   **When to Use:** Ideal for games or simulations with disconnected areas (e.g., portals, wormholes) where standard ray traversal would fail or require complex scene graph management [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)
