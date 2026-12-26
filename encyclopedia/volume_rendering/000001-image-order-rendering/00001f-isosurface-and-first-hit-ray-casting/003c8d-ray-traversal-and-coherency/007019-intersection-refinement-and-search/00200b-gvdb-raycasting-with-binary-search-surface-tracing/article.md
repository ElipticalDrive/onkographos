# GVDB Raycasting with Binary Search Surface Tracing

Also called: GVDB Shading and Screen-Space Flow/Depth, SDF Raycast with Binary Search Refinement, custom_iso_kernel shading, flow computation, raySurfaceTrilinearBrickCustom

## Overview
This method renders isosurfaces from a GVDB sparse voxel dataset by combining a fixed-step coarse ray march with a binary search refinement on a Signed Distance Field (SDF) [S1, S2, unofficial]. It distinguishes itself from standard voxel traversal by adjusting the search interval boundaries to compensate for trilinear interpolation artifacts, and by computing screen-space flow and ambient occlusion directly during the shading pass [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** GVDB sparse voxel dataset with an SDF channel; current and next view matrices; light direction $\mathbf{l}$; eye direction $\mathbf{e}$; viewport bounds $[minX, minY, maxX, maxY]$; parameters `SCN_THRESH` (isosurface threshold), `SCN_PSTEP` (march step size), `binarySearchSteps` (refinement iterations, typically 10) [S1, S2, unofficial].
*   **Output:** Per-pixel hit point $\mathbf{p}_{hit}$, surface normal $\mathbf{n}$, color $C$, screen-space flow vector $\mathbf{flow}$, depth, and ambient occlusion value [S2, unofficial].

**Data Structures:**
*   **VolumeSampler:** A functor or kernel function that accesses the GVDB volume. It takes integer voxel coordinates $(x, y, z)$ and returns the SDF value. If the coordinate is outside the valid volume or in an empty leaf, it returns a default value `SDF_FAR_OUTSIDE` [S1, unofficial].
*   **Ray State:** Per-pixel ray origin $\mathbf{rpos}$ and direction $\mathbf{rdir}$ derived from view matrices [S2, unofficial].

**Algorithm Steps:**

1.  **Ray Initialization:**
    For each pixel within the viewport, compute the ray origin $\mathbf{rpos}$ and direction $\mathbf{rdir}$ from the current view matrix [S2, unofficial].

2.  **Coarse Marching:**
    Initialize current distance $t_{current} = 0$ [G]. Loop while $t_{current}$ is within volume bounds and the node at the current position is valid:
    *   Convert world position $\mathbf{p} = \mathbf{rpos} + t_{current} \mathbf{rdir}$ to index coordinates $p$:
        $$ p = \frac{\mathbf{p} - v_{min}}{v_{del}[0]} $$
        where $v_{min}$ is the node minimum bounds and $v_{del}[0]$ is the voxel size [S2, unofficial].
    *   Sample the SDF at the interpolated world position $\mathbf{p}$ [S2, unofficial]. If the SDF value is $\ge SCN\_THRESH$, the surface has been entered. Break the loop [S2, unofficial].
    *   Otherwise, advance the ray: $t_{current} \leftarrow t_{current} + SCN\_PSTEP$ [S2, unofficial].

3.  **Binary Search Refinement:**
    If a hit was detected during the coarse march (SDF $\ge SCN\_THRESH$ at $t_{current}$), refine the intersection:
    *   Define the search interval $[t_{lower}, t_{upper}] = [t_{current} - SCN\_PSTEP, t_{current}]$ [S2, unofficial].
    *   **Boundary Adjustment:**
        *   Let $\mathbf{pos}_0$ be the point at $t_{lower}$ [G]. If $SDF(\mathbf{pos}_0) < 0$ (below surface), step $\mathbf{pos}_0$ back by $0.5$ units up to 4 times until $SDF(\mathbf{pos}_0) \ge 0$ [S1, unofficial].
        *   Let $\mathbf{pos}_1$ be the point at $t_{upper}$ [G]. If $SDF(\mathbf{pos}_1) > 0$ (above surface), step $\mathbf{pos}_1$ forward by $0.5$ units up to 4 times until $SDF(\mathbf{pos}_1) \le 0$ [S1, unofficial].
    *   **Bisection Loop:**
        For $i = 0$ to $binarySearchSteps - 1$:
        *   Calculate midpoint distance $t_{mid} = 0.5 \cdot (t_{lower} + t_{upper})$ [S2, unofficial].
        *   Calculate position $\mathbf{p}_{mid} = \mathbf{rpos} + t_{mid} \mathbf{rdir}$ [G].
        *   Sample SDF at $\mathbf{p}_{mid}$.
        *   If $SDF(\mathbf{p}_{mid}) \ge SCN\_THRESH$, set $t_{upper} = t_{mid}$ [S2, unofficial].
        *   Else, set $t_{lower} = t_{mid}$ [S2, unofficial].
    *   **Final Position:**
        Select the final distance as the one ($t_{lower}$ or $t_{upper}$) with the smaller absolute SDF value [S1, unofficial].
        Compute final hit point $\mathbf{p}_{hit} = \mathbf{rpos} + t_{hit} \mathbf{rdir}$ [S2, unofficial].

4.  **Normal Computation:**
    If `normal_enabled` is true:
    *   Compute the normal by interpolating the raw SDF gradient at the hit position using `get_interpolated_raw_sdf_gradient` and normalizing it [S1, unofficial].

5.  **Shading:**
    *   **Ambient:** Start with ambient color [S2, unofficial].
    *   **Diffuse:** $C_{diff} = C_{diff\_color} \cdot \max(0, \mathbf{n} \cdot \mathbf{l})$, where $\mathbf{l}$ is the light direction [S2, unofficial].
    *   **Specular:**
        *   Compute reflection vector $\mathbf{R} = \text{reflect}(\mathbf{l}, \mathbf{n})$ [S2, unofficial].
        *   Compute eye direction $\mathbf{E}$ (from hit point to camera) [G].
        *   $C_{spec} = C_{spec\_color} \cdot \frac{\alpha + 2}{6.82} \cdot \max(0, \mathbf{R} \cdot \mathbf{E})^\alpha$, where $\alpha$ is `specularExponent` [S2, unofficial].
    *   Total Color: $C = C_{amb} + C_{diff} + C_{spec}$ [S2, unofficial].

6.  **Screen-Space Flow:**
    *   Project $\mathbf{p}_{hit}$ into screen space using the current view matrix to get $\mathbf{s}_{curr}$ [S2, unofficial].
    *   Project $\mathbf{p}_{hit}$ into screen space using the next view matrix to get $\mathbf{s}_{next}$ [S2, unofficial].
    *   Compute flow: $\mathbf{flow} = 0.5 \cdot (\mathbf{s}_{curr} - \mathbf{s}_{next})$ [S2, unofficial].

7.  **Ambient Occlusion (AO):**
    *   Compute AO at $\mathbf{p}_{hit}$ (implementation details not given in sources) [G].

8.  **Output:**
    *   Write $\mathbf{p}_{hit}$, $\mathbf{n}$, $C$, $\mathbf{flow}$, depth, and AO to the respective output buffers [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vec3(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vec3(self.x / s, self.y / s, self.z / s)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self):
        l = self.length()
        return self / l if l > 1e-8 else Vec3()

def gvdb_raycast_binary_search(rpos, rdir, gvdb, scn_thresh, scn_pstep, binary_search_steps, 
                               specular_exponent, normal_enabled, light_dir, eye_dir, 
                               ambient_color, diffuse_color, specular_color, 
                               current_view_matrix, next_view_matrix, viewport):
    # 1. Ray Initialization
    # Viewport bounds check is assumed handled by the caller/kernel launch configuration.
    
    # 2. Coarse Marching
    t_current = 0.0
    hit_found = False
    max_steps = 10000 # Safety bound to prevent infinite loops
    
    for _ in range(max_steps):
        p_world = rpos + rdir * t_current
        
        # Convert to index coordinates for bounds check
        node = gvdb.get_node_at_point(p_world)
        if node is None:
            break
            
        v_min = node.v_min
        v_del = node.voxel_size
        p_idx = (p_world - v_min) / v_del[0]
        
        # Check volume bounds in index space
        if p_idx.x < 0 or p_idx.y < 0 or p_idx.z < 0:
            break
        if p_idx.x >= gvdb.res[0] or p_idx.y >= gvdb.res[1] or p_idx.z >= gvdb.res[2]:
            break
            
        # Sample SDF at interpolated world position
        sdf_val = gvdb.get_voxel(p_world, channel='SDF', defval=1e9)
        
        if sdf_val >= scn_thresh:
            hit_found = True
            break
            
        t_current += scn_pstep
        
    if not hit_found:
        return None, None, ambient_color, Vec3(), 0.0, 0.0
        
    # 3. Binary Search Refinement
    t_lower = t_current - scn_pstep
    t_upper = t_current
    
    # Boundary Adjustment
    pos0 = rpos + rdir * t_lower
    sdf0 = gvdb.get_voxel(pos0, channel='SDF', defval=1e9)
    dir_norm = rdir.normalize()
    
    for _ in range(4):
        if sdf0 < 0:
            pos0 = pos0 - dir_norm * 0.5
            sdf0 = gvdb.get_voxel(pos0, channel='SDF', defval=1e9)
        else:
            break
            
    pos1 = rpos + rdir * t_upper
    sdf1 = gvdb.get_voxel(pos1, channel='SDF', defval=1e9)
    
    for _ in range(4):
        if sdf1 > 0:
            pos1 = pos1 + dir_norm * 0.5
            sdf1 = gvdb.get_voxel(pos1, channel='SDF', defval=1e9)
        else:
            break
            
    # Bisection Loop
    for _ in range(binary_search_steps):
        t_mid = 0.5 * (t_lower + t_upper)
        p_mid = rpos + rdir * t_mid
        
        node_mid = gvdb.get_node_at_point(p_mid)
        if node_mid is None:
            break
            
        sdf_mid = gvdb.get_voxel(p_mid, channel='SDF', defval=1e9)
        
        if sdf_mid >= scn_thresh:
            t_upper = t_mid
        else:
            t_lower = t_mid
            
    # Final Position Selection
    sdf_lower = gvdb.get_voxel(rpos + rdir * t_lower, channel='SDF', defval=1e9)
    sdf_upper = gvdb.get_voxel(rpos + rdir * t_upper, channel='SDF', defval=1e9)
    t_hit = t_lower if abs(sdf_lower) < abs(sdf_upper) else t_upper
    p_hit = rpos + rdir * t_hit
    
    # 4. Normal Computation
    normal = None
    if normal_enabled:
        grad = gvdb.get_interpolated_raw_sdf_gradient(p_hit)
        normal = grad.normalize()
        
    # 5. Shading
    color = ambient_color
    
    # Diffuse
    if normal is not None:
        diff_term = max(0.0, normal.dot(light_dir))
        color = color + diffuse_color * diff_term
        
        # Specular
        r_vec = light_dir - normal * (2.0 * light_dir.dot(normal))
        spec_term = max(0.0, r_vec.dot(eye_dir)) ** specular_exponent
        color = color + specular_color * ((specular_exponent + 2) / 6.82) * spec_term
        
    # 6. Screen-Space Flow
    s_curr = project_to_screen(p_hit, current_view_matrix)
    s_next = project_to_screen(p_hit, next_view_matrix)
    flow = (s_curr - s_next) * 0.5
    
    # 7. Ambient Occlusion
    # AO computation details not provided in sources
    ao = 0.0
    
    # 8. Depth
    depth = s_curr.z
    
    return p_hit, normal, color, flow, depth, ao

def project_to_screen(point, view_matrix):
    # Standard perspective projection: clip -> ndc -> screen
    # Assumes view_matrix is a list of 4 Vec3 rows (or similar structure)
    w = view_matrix[3].x * point.x + view_matrix[3].y * point.y + view_matrix[3].z * point.z + view_matrix[3].w
    if w == 0: w = 1e-6
    x = (view_matrix[0].x * point.x + view_matrix[0].y * point.y + view_matrix[0].z * point.z + view_matrix[0].w) / w
    y = (view_matrix[1].x * point.x + view_matrix[1].y * point.y + view_matrix[1].z * point.z + view_matrix[1].w) / w
    z = (view_matrix[2].x * point.x + view_matrix[2].y * point.y + view_matrix[2].z * point.z + view_matrix[2].w) / w
    # Convert to normalized screen coordinates [0, 1]
    return Vec3(x * 0.5 + 0.5, y * 0.5 + 0.5, z)
```

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ where $N$ is the number of pixels and $M$ is the number of coarse steps plus binary search iterations [G]. The coarse step size `SCN_PSTEP` determines the number of coarse steps [S2, unofficial].
*   **Memory Complexity:** $O(1)$ per ray, as it only stores current ray state and a few temporary variables [G].
*   **Strengths:** Handles sparse voxel data efficiently; achieves high precision via binary search; integrates screen-space flow and AO computation directly into the shading pass [S1, S2, unofficial].
*   **Limitations:** Requires precomputed SDF data; precision is limited by `binarySearchSteps` [S1, S2, unofficial].
*   **When to use:** When rendering isosurfaces from GVDB sparse voxel datasets on GPU, especially when flow vectors or AO are needed [S2, unofficial].

## Background
This method is implemented within the Godot Voxel plugin ecosystem, specifically in the `raySurfaceTrilinearBrickCustom` function [S2, unofficial]. The approach of using binary search for surface refinement in voxel raycasting is a common technique to improve precision over simple linear interpolation, particularly when dealing with SDFs [S1, S2, unofficial]. The specific boundary adjustment logic (stepping back/forward by 0.5 units) addresses the artifact where trilinear interpolation causes the surface to appear shifted relative to the voxel grid [S1, unofficial].

## Sources
[S1] Zylann/godot_voxel, https://github.com/Zylann/godot_voxel, fetched 2026-10-26 (unofficial)
[S2] Learning adaptive sampling and reconstruction for Volume Visualization, https://github.com/shamanDevel/AdaptiveSampling, fetched 2026-10-27 (unofficial)
