# VDI Rendering by Raycasting

Also called: Cuboid Voxel Stepping for VDIs, NDC Space Raycasting, Supersegment List Traversal, VDI Raycasting Rendering, Voxel Stepping, Voxel Stepping VDI Rendering

## Overview
This method renders Volumetric Depth Images (VDIs) by casting rays from a new viewpoint into the Normalized Device Coordinate (NDC) space of the original view, where supersegment lists form a regular 2D grid of cuboids [S1]. Unlike object-space approaches that generate explicit geometry for each supersegment, this technique uses Amanatides-Woo voxel traversal to step through the grid, enabling efficient early ray termination and better scaling for large VDIs [S1].

## How it works
**Inputs:**
*   Original view $V_0$ with viewport resolution $w \times h$ and projection/view matrices [S1].
*   New viewpoint $V_N$ [S1].
*   VDI data structure: a set of supersegment lists $\mathbb{L}$, where each list $\mathbb{L}_i$ contains a sorted list of supersegments $\mathbb{S}$ [S1].
*   Volume bounding box in world space [S1].

**Outputs:**
*   Final pixel color for each pixel in $V_N$ [S1].

**Data Structures:**
*   **NDC Space:** The coordinate system of $V_0$ mapped to $[-1, 1]$ on all axes [S1].
*   **Supersegment Lists ($\mathbb{L}$):** In NDC space, these form a regular 2D grid of cuboids [S1]. Each cell in the grid corresponds to a list $\mathbb{L}_i$ [S1].
    *   Cell width: $2/w$.
    *   Cell height: $2/h$.
*   **Supersegments ($\mathbb{S}$):** Within each list $\mathbb{L}_i$, supersegments are sorted by position [S1]. Each $\mathbb{S}_j^i$ is a cuboid in NDC space [S1].

**Parameters:**
*   $V_O$: Origin viewpoint whose NDC space is used as the coordinate system for transforming supersegment lists and performing ray marching [S1].

**Steps:**
1.  **Ray Generation & Clipping:** Cast a ray for each pixel into the VDI [S1]. Determine start ($t_{near}$) and end ($t_{far}$) points by intersecting the ray with the viewport used to create the VDI and the volume bounding box [S1].
2.  **NDC Transformation:** Transform all supersegment lists $\mathbb{L}$ from irregular pyramidal frustums to cuboids in the NDC space of the origin viewpoint $V_O$ [S1]. Transform the ray into this space [S1].
3.  **Voxel Traversal (List Level):** Traverse the transformed cuboids using the Amanatides-Woo voxel traversal algorithm [S1]. This determines the next intersected list $\mathbb{L}_i$ and the intersection points with $\mathbb{L}_i$ [S1].
4.  **Supersegment Search:** For each intersected list $\mathbb{L}_i$, find the supersegments $\mathbb{S}$ covering the region between the entry and exit points of the ray within that list [S1]. Leverage spatial smoothness in the data: once the first intersecting supersegment is found, subsequent ones are located via adjacency search (checking the next sorted element) [S1].
5.  **Intersection Length & Color Accumulation:** Calculate the intersection length of the ray with each supersegment $\mathbb{S}_j^i$ in NDC space [S1]. Use this length to adjust the color contribution from the supersegment [S1]. Accumulate the adjusted color contributions from all supersegments using alpha compositing to produce the final pixel color [S1].
6.  **Empty Space Skipping:** Skip empty lists or supersegments during traversal to reduce computation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __getitem__(self, i): return (self.x, self.y, self.z)[i]
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z

def render_vdi_ray_casting(view_V0, view_VN, vdi_lists, volume_bbox):
    """
    view_V0: Original view info (resolution w, h, projection matrix, inverse view matrix)
    view_VN: New view info (camera position, orientation, resolution)
    vdi_lists: 2D array of lists L_i, where each L_i is a list of supersegments S_j^i (pre-transformed to NDC)
    volume_bbox: Bounding box of the volume in world space
    """
    w, h = view_V0.resolution
    cell_w, cell_h = 2.0 / w, 2.0 / h
    grid_cols, grid_rows = w, h
    image = [[(0.0, 0.0, 0.0, 0.0) for _ in range(w)] for _ in range(h)]
    
    # Precompute NDC bounds for volume [G]
    vol_ndc_min, vol_ndc_max = transform_bbox_to_ndc(volume_bbox, view_V0)
    
    for y in range(view_VN.resolution[1]):
        for x in range(view_VN.resolution[0]):
            # 1. Generate ray in world space [G]
            ray_o, ray_d = compute_ray_from_pixel(view_VN, x, y)
            
            # 2. Clip ray to volume and VDI viewport in world space [S1]
            t_near, t_far = clip_ray_to_bbox_and_viewport(ray_o, ray_d, volume_bbox, view_V0)
            if t_near > t_far:
                continue
                
            # 3. Transform ray to NDC space of V0 [S1]
            ndc_o = transform_point_to_ndc(ray_o, view_V0)
            ndc_d = transform_vector_to_ndc(ray_d, view_V0)
            
            # Map world-space t bounds to NDC-space t bounds [G]
            t_near_ndc = ndc_o.z + (t_near * ndc_d.z)
            t_far_ndc = ndc_o.z + (t_far * ndc_d.z)
            t_near_ndc = max(t_near_ndc, vol_ndc_min.z)
            t_far_ndc = min(t_far_ndc, vol_ndc_max.z)
            if t_near_ndc > t_far_ndc:
                continue
                
            # 4. Amanatides-Woo 2D traversal in NDC grid [S1]
            # NDC range is [-1, 1], cell size is cell_w, cell_h
            min_x, min_y = -1.0, -1.0
            ix = int((ndc_o.x - min_x) / cell_w)
            iy = int((ndc_o.y - min_y) / cell_h)
            ix = max(0, min(grid_cols - 1, ix))
            iy = max(0, min(grid_rows - 1, iy))
            
            step_x = 1 if ndc_d.x > 0 else -1
            step_y = 1 if ndc_d.y > 0 else -1
            
            t_max_x = (ix + 1) * cell_w - ndc_o.x if ndc_d.x > 0 else ix * cell_w - ndc_o.x
            t_max_y = (iy + 1) * cell_h - ndc_o.y if ndc_d.y > 0 else iy * cell_h - ndc_o.y
            t_delta_x = cell_w / abs(ndc_d.x) if abs(ndc_d.x) > 1e-8 else float('inf')
            t_delta_y = cell_h / abs(ndc_d.y) if abs(ndc_d.y) > 1e-8 else float('inf')
            
            acc_color = (0.0, 0.0, 0.0, 0.0)
            acc_alpha = 0.0
            curr_s_idx = 0
            
            # Traverse until ray exits volume bounds or grid
            while (0 <= ix < grid_cols and 0 <= iy < grid_rows) and (t_max_x < t_far_ndc or t_max_y < t_far_ndc):
                if t_max_x < t_max_y:
                    ix += step_x
                    t_max_x += t_delta_x
                else:
                    iy += step_y
                    t_max_y += t_delta_y
                
                s_list = vdi_lists[iy][ix]
                if not s_list:
                    continue
                    
                # Intersect ray with list cell cuboid in NDC [S1]
                x_min, x_max = min_x + ix * cell_w, min_x + (ix + 1) * cell_w
                y_min, y_max = min_y + iy * cell_h, min_y + (iy + 1) * cell_h
                t_entry, t_exit = intersect_ray_cuboid(ndc_o, ndc_d, x_min, x_max, y_min, y_max, vol_ndc_min.z, vol_ndc_max.z)
                
                if t_entry > t_exit:
                    continue
                    
                t_entry = max(t_entry, t_near_ndc)
                t_exit = min(t_exit, t_far_ndc)
                if t_entry > t_exit:
                    continue
                    
                # 5. Supersegment Search with spatial smoothness [S1]
                for k in range(curr_s_idx, len(s_list)):
                    s = s_list[k]
                    t_s_in, t_s_out = intersect_ray_cuboid(ndc_o, ndc_d, s.x_min, s.x_max, s.y_min, s.y_max, s.z_min, s.z_max)
                    if t_s_in > t_s_out:
                        continue
                        
                    t_clip_in = max(t_s_in, t_entry)
                    t_clip_out = min(t_s_out, t_exit)
                    if t_clip_in > t_clip_out:
                        continue
                        
                    # 6. Intersection Length & Color Accumulation [S1]
                    length = t_clip_out - t_clip_in
                    color_s, alpha_s = s.get_color_alpha()
                    
                    weight = length
                    c = (color_s[0] * weight, color_s[1] * weight, color_s[2] * weight)
                    a = alpha_s * weight
                    
                    acc_color = (
                        acc_color[0] + c[0] * (1.0 - acc_alpha),
                        acc_color[1] + c[1] * (1.0 - acc_alpha),
                        acc_color[2] + c[2] * (1.0 - acc_alpha)
                    )
                    acc_alpha = acc_alpha + a * (1.0 - acc_alpha)
                    
                    if acc_alpha > 0.99:
                        break
                    curr_s_idx = k + 1
                    
                if acc_alpha > 0.99:
                    break
                    
            image[y][x] = acc_color
    return image

def clip_ray_to_bbox_and_viewport(ray_o, ray_d, bbox, view_V0):
    # Intersect with viewport plane of V0 [S1]
    t_vp = intersect_ray_plane(ray_o, ray_d, view_V0.viewport_plane)
    if t_vp < 0: t_vp = float('inf')
    # Intersect with volume bounding box [S1]
    t_near_vol, t_far_vol = intersect_ray_aabb(ray_o, ray_d, bbox)
    return max(t_vp, t_near_vol), t_far_vol

def transform_point_to_ndc(p, view_V0):
    # Apply view matrix
    vx = view_V0.view[0][0]*p.x + view_V0.view[0][1]*p.y + view_V0.view[0][2]*p.z + view_V0.view[0][3]
    vy = view_V0.view[1][0]*p.x + view_V0.view[1][1]*p.y + view_V0.view[1][2]*p.z + view_V0.view[1][3]
    vz = view_V0.view[2][0]*p.x + view_V0.view[2][1]*p.y + view_V0.view[2][2]*p.z + view_V0.view[2][3]
    vw = view_V0.view[3][0]*p.x + view_V0.view[3][1]*p.y + view_V0.view[3][2]*p.z + view_V0.view[3][3]
    # Apply proj matrix and perspective divide [G]
    cx = view_V0.proj[0][0]*vx + view_V0.proj[0][1]*vy + view_V0.proj[0][2]*vz + view_V0.proj[0][3]
    cy = view_V0.proj[1][0]*vx + view_V0.proj[1][1]*vy + view_V0.proj[1][2]*vz + view_V0.proj[1][3]
    cz = view_V0.proj[2][0]*vx + view_V0.proj[2][1]*vy + view_V0.proj[2][2]*vz + view_V0.proj[2][3]
    cw = view_V0.proj[3][0]*vx + view_V0.proj[3][1]*vy + view_V0.proj[3][2]*vz + view_V0.proj[3][3]
    return Vec3(cx/cw, cy/cw, cz/cw)

def transform_vector_to_ndc(v, view_V0):
    # Transform direction vector to NDC space [G]
    vx = view_V0.view[0][0]*v.x + view_V0.view[0][1]*v.y + view_V0.view[0][2]*v.z
    vy = view_V0.view[1][0]*v.x + view_V0.view[1][1]*v.y + view_V0.view[1][2]*v.z
    vz = view_V0.view[2][0]*v.x + view_V0.view[2][1]*v.y + view_V0.view[2][2]*v.z
    cx = view_V0.proj[0][0]*vx + view_V0.proj[0][1]*vy + view_V0.proj[0][2]*vz
    cy = view_V0.proj[1][0]*vx + view_V0.proj[1][1]*vy + view_V0.proj[1][2]*vz
    cz = view_V0.proj[2][0]*vx + view_V0.proj[2][1]*vy + view_V0.proj[2][2]*vz
    cw = view_V0.proj[3][0]*vx + view_V0.proj[3][1]*vy + view_V0.proj[3][2]*vz
    return Vec3(cx/cw, cy/cw, cz/cw)

def transform_bbox_to_ndc(bbox, view_V0):
    corners = [transform_point_to_ndc(p, view_V0) for p in bbox.corners]
    mins = [min(c[i] for c in corners) for i in range(3)]
    maxs = [max(c[i] for c in corners) for i in range(3)]
    return Vec3(*mins), Vec3(*maxs)

def intersect_ray_plane(ray_o, ray_d, plane):
    denom = ray_d.dot(plane.normal)
    if abs(denom) < 1e-8: return float('inf')
    return -(ray_o.dot(plane.normal) + plane.d) / denom

def intersect_ray_aabb(ray_o, ray_d, bbox):
    t_min, t_max = -float('inf'), float('inf')
    for i in range(3):
        if abs(ray_d[i]) < 1e-8:
            if ray_o[i] < bbox.min[i] or ray_o[i] > bbox.max[i]: return float('inf'), -float('inf')
        else:
            t1 = (bbox.min[i] - ray_o[i]) / ray_d[i]
            t2 = (bbox.max[i] - ray_o[i]) / ray_d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_min, t_max

def intersect_ray_cuboid(ray_o, ray_d, x_min, x_max, y_min, y_max, z_min, z_max):
    t_min, t_max = -float('inf'), float('inf')
    for i, (mn, mx) in enumerate([(x_min, x_max), (y_min, y_max), (z_min, z_max)]):
        if abs(ray_d[i]) < 1e-8:
            if ray_o[i] < mn or ray_o[i] > mx: return float('inf'), -float('inf')
        else:
            t1 = (mn - ray_o[i]) / ray_d[i]
            t2 = (mx - ray_o[i]) / ray_d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_min, t_max
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision in NDC space may affect traversal accuracy. Use double precision if necessary [G].
*   **Empty Regions:** The algorithm proposes methods to skip empty regions. Implement a check for empty lists or supersegments to avoid unnecessary traversal [S1].
*   **Degenerate Input:** If the ray is parallel to a grid cell face, handle division by zero in DDA step calculations by checking `abs(ndc_d[i]) < epsilon` [G].
*   **Early Termination:** Implement early ray termination when accumulated alpha exceeds a threshold (e.g., 0.99) to save computation [G].

## Operating characteristics
*   **Time Complexity:** Depends on the number of supersegments intersected by each ray. The Amanatides-Woo traversal is efficient, with $O(1)$ per grid cell visited [G]. The supersegment search is linear in the number of supersegments per list, but spatial smoothness allows for adjacency search, reducing the average case [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Scales better to large VDIs than object-space approaches because it avoids generating geometry for each supersegment. Allows early ray termination [S1].
*   **Strengths:** No explicit geometry generation, efficient traversal, early ray termination, leverages anisotropy of VDI [S1].
*   **Limitations:** Requires VDI data structure to be pre-computed. Precision issues in NDC space [S1].
*   **When to Use:** Real-time rendering of large volumes using VDIs [S1].
*   **When Not to Use:** When VDI pre-computation is not feasible or when the volume is small and object-space rendering is simpler [S1].

## Background
This method was proposed in "Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates" [S1]. It builds on the Amanatides-Woo voxel traversal algorithm [2] and aims to improve upon object-space raycasting methods that generate explicit geometry for supersegments [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
