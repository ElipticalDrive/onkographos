# Volumetric Depth Image (VDI) Rendering

Also called: Raycasting of Volumetric Depth Images, VDI raycasting

## Overview
Volumetric Depth Image (VDI) rendering is an image-order method that decouples expensive volume integration from interactive viewpoint changes by compositing pre-computed segments (supersegments) stored in a VDI, rather than integrating the volume rendering integral directly [S1]. It differs from standard direct volume ray casting by replacing per-pixel sample accumulation with geometric intersection tests against view-dependent supersegments, and from object-order methods by achieving frame rates an order of magnitude higher near the generation viewpoint while maintaining quality [S1].

## How it works
**Inputs and Outputs**
- **Input**: A Volumetric Depth Image (VDI) generated from a source viewpoint $V_0$, a new target viewpoint $V_N$ (defined by camera origin $\mathbf{o}_N$ and direction $\mathbf{d}_N$), and the projection matrices of $V_0$ [S1].
- **Output**: A 2D image where each pixel $(x, y)$ contains the accumulated color $\mathbf{C}_{out}$ and opacity $\alpha_{out}$ [S1].

**Data Structures**
The VDI consists of $N_L$ lists, one for each ray in the generation viewport [S1].
- $N_L$: Number of lists, determined by the viewport resolution (number of rays) [S1].
- $L_i$: The list of supersegments for ray $i$ [S1].
- $N_S$: The maximum number of supersegments allowed in each list $L_i$ [S1].
- $S_j^i$: The $j$-th supersegment in list $L_i$ [S1]. It stores:
    - $f(S_j^i)$: Distance from the near-plane to the front face of the supersegment [S1].
    - $b(S_j^i)$: Distance from the near-plane to the back face of the supersegment [S1].
    - $\mathbf{C}_j^i$: Accumulated color between $f(S_j^i)$ and $b(S_j^i)$ [S1].
    - $\alpha_j^i$: Accumulated opacity between $f(S_j^i)$ and $b(S_j^i)$ [S1].
- Fully transparent regions are excluded from supersegments [S1].

**Algorithm Steps**
1. **Ray Definition**: For each pixel $(x, y)$ in the target image, define a ray $r(t) = \mathbf{o}_N + t\mathbf{d}_N$ [G].
2. **NDC Conversion**: Convert the ray's start point $\mathbf{o}_N$ and a point far along the direction $\mathbf{o}_N + \mathbf{d}_N \cdot D_{max}$ from world space to the Normalized Device Coordinate (NDC) space of the generation viewpoint $V_0$ [S1].
3. **NDC Intersection**: Step through the list $L_i$ in NDC space to determine intersection points $S$ [S1]. In NDC space, the supersegments form simplified geometric shapes, allowing for efficient intersection calculation compared to irregular pyramidal frustums in world space [S1].
4. **World Space Conversion**: Convert the intersection points $S$ determined in NDC space back to world space [S1].
5. **Length Calculation**: Determine the length of the intersection segment in world space using the converted points [S1].
6. **Compositing**: Composite the supersegments along the ray using the front-to-back volume rendering equation [S1]. For each intersected supersegment $S_j^i$, update the accumulator:
    $$
    \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{C}_j^i \cdot \alpha_j^i
    $$
    $$
    \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_j^i
    $$
    Initialize $\mathbf{C}_{acc} = (0,0,0)$ and $\alpha_{acc} = 0$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_vdi(vdi_lists, camera_origin, camera_direction, proj_matrix_v0, inv_proj_matrix_v0, image_width, image_height):
    """
    Renders an image using Volumetric Depth Image (VDI) raycasting.
    
    Args:
        vdi_lists: List of lists. vdi_lists[i] contains supersegments for ray i.
                   Each supersegment is a tuple: (f, b, C_acc, alpha_acc).
        camera_origin: np.array([x, y, z]), origin of the new viewpoint V_N.
        camera_direction: np.array([x, y, z]), normalized viewing direction of V_N.
        proj_matrix_v0: 4x4 numpy array, projection matrix of the generation viewpoint V_0.
        inv_proj_matrix_v0: 4x4 numpy array, inverse projection matrix of V_0.
        image_width: int, width of the output image.
        image_height: int, height of the output image.
        
    Returns:
        image: 2D numpy array of shape (image_height, image_width, 3), the rendered color image.
    """
    image = np.zeros((image_height, image_width, 3))
    large_value = 1000.0
    
    for y in range(image_height):
        for x in range(image_width):
            # 1. Ray definition in world space
            ray_o = camera_origin
            ray_d = camera_direction
            
            # 2. Convert ray endpoints to NDC space of V_0
            p_start_ndc = project_to_ndc(ray_o, proj_matrix_v0)
            p_end_ndc = project_to_ndc(ray_o + ray_d * large_value, proj_matrix_v0)
            
            # 3. Find corresponding VDI ray list based on NDC coordinates
            i = get_ray_index(p_start_ndc, image_width, image_height)
            L_i = vdi_lists[i]
            
            # 4. NDC Intersection: step through L_i to find intersections
            intersections = []
            for seg in L_i:
                f_ndc = seg[0]
                b_ndc = seg[1]
                # In NDC space, supersegments are axis-aligned intervals along the ray direction
                ndc_min = np.array([f_ndc, f_ndc, f_ndc])
                ndc_max = np.array([b_ndc, b_ndc, b_ndc])
                hit = intersect_ray_aabb(p_start_ndc, p_end_ndc, ndc_min, ndc_max)
                if hit is not None:
                    intersections.append((seg, hit))
            
            # 5. Convert intersections back to world space and compute lengths
            intersections.sort(key=lambda h: h[1].t)
            C_acc = np.array([0.0, 0.0, 0.0])
            alpha_acc = 0.0
            
            for seg, hit in intersections:
                entry_world = unproject_ndc(hit.entry_ndc, inv_proj_matrix_v0)
                exit_world = unproject_ndc(hit.exit_ndc, inv_proj_matrix_v0)
                length = np.linalg.norm(exit_world - entry_world)
                
                # Scale opacity for partial traversal within the supersegment
                seg_length = seg[1] - seg[0]
                alpha_eff = seg[3] * (length / seg_length) if seg_length > 0 else 0.0
                C_eff = seg[2]
                
                # 6. Compositing
                C_acc = C_acc + (1.0 - alpha_acc) * C_eff * alpha_eff
                alpha_acc = alpha_acc + (1.0 - alpha_acc) * alpha_eff
                
            image[y, x] = C_acc
            
    return image

def project_to_ndc(point_world, P):
    """Projects a world space point to NDC space using projection matrix P."""
    point_cam = P @ np.append(point_world, 1.0)
    if point_cam[3] == 0:
        return None
    return point_cam[:3] / point_cam[3]

def unproject_ndc(ndc_point, P_inv):
    """Unprojects an NDC point to world space using inverse projection matrix P_inv."""
    point_cam = np.append(ndc_point, 1.0)
    point_world_hom = P_inv @ point_cam
    if point_world_hom[3] == 0:
        return None
    return point_world_hom[:3] / point_world_hom[3]

def intersect_ray_aabb(ray_o_ndc, ray_d_ndc, box_min, box_max):
    """Intersects a ray segment with an axis-aligned box in NDC space using the slab method."""
    t_min = -np.inf
    t_max = np.inf
    for i in range(3):
        if ray_d_ndc[i] == 0:
            if ray_o_ndc[i] < box_min[i] or ray_o_ndc[i] > box_max[i]:
                return None
        else:
            t1 = (box_min[i] - ray_o_ndc[i]) / ray_d_ndc[i]
            t2 = (box_max[i] - ray_o_ndc[i]) / ray_d_ndc[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
        if t_min > t_max:
            return None
    if t_max < 0 or t_min > 1.0:
        return None
    t_entry = t_min
    t_exit = t_max
    entry_ndc = ray_o_ndc + ray_d_ndc * t_entry
    exit_ndc = ray_o_ndc + ray_d_ndc * t_exit
    class Hit:
        def __init__(self, entry_ndc, exit_ndc, t):
            self.entry_ndc = entry_ndc
            self.exit_ndc = exit_ndc
            self.t = t
    return Hit(entry_ndc, exit_ndc, t_entry)

def get_ray_index(ndc_point, width, height):
    """Maps an NDC point to the closest VDI ray list index."""
    # NDC coordinates are typically in [-1, 1]. Map to pixel grid.
    px = int((ndc_point[0] + 1.0) * 0.5 * width)
    py = int((ndc_point[1] + 1.0) * 0.5 * height)
    px = max(0, min(width - 1, px))
    py = max(0, min(height - 1, py))
    return py * width + px
```

**Parameters**
- $N_S$: Maximum number of supersegments per list. Pre-set during VDI generation [S1].
- $N_L$: Number of lists, equal to the viewport resolution during VDI generation [S1].

**Edge Cases and Pitfalls**
- **Irregular Geometry**: VDI segments are irregular pyramidal frustums in world space due to perspective projection, making direct intersection calculations complex [S1]. This is mitigated by performing intersections in NDC space [S1].
- **Viewpoint Dependency**: The VDI is view-dependent and optimized for the generation viewpoint $V_0$ [S1].
- **Memory Access**: The method minimizes memory accesses by exploiting spatial homogeneity in the data [S1].

## Operating characteristics
- **Time Complexity**: The rendering time is dominated by the intersection tests in NDC space and the compositing of supersegments [S1].
- **Memory Complexity**: The VDI size is proportional to $N_L \times N_S$ [S1].
- **Performance**: Achieves frame rates an order of magnitude higher than previous object-order rendering algorithms near the generation viewpoint, while maintaining quality comparable to ground-truth volume rendering [S1].
- **Strengths**: Efficient for remote visualization, interactive frame rates for high-resolution displays, reduced calculations and memory accesses compared to previous raycasting approaches [S1].
- **Limitations**: Requires pre-computation and streaming of VDIs, and performance is optimized near the generation viewpoint [S1].

## Background
VDI rendering was introduced by Frey et al. [10] as a compact view-dependent volume representation [S1]. The method was further optimized for efficient raycasting by Brady et al. [5] and Lochmann et al. [21] [S1]. The specific algorithm described here, which simplifies intersections in NDC space, was proposed in 2023 [S1]. It is used in remote visualization settings to enable interactive visualization of large volumes at high frame rates [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
