# AMR Volume Ray-Casting
Also called: native AMR marching, ray-marching the AMR octree

## Overview
AMR Volume Ray-Casting is a volume rendering technique that ray-marches Adaptive Mesh Refinement (AMR) octrees directly without resampling to a uniform grid, avoiding the $(2^{l_{max}})^3$ memory blow-up [S1, unofficial]. It solves the problem of efficiently visualizing sparse, multi-resolution simulation data by storing each leaf once in a per-level hash and stepping by the local cell size, ensuring computational cost scales with the actual simulation data rather than the bounding box [S1, unofficial]. Unlike uniform grid resampling, which incurs memory, time, and quality costs, this method maintains native resolution [S2, unofficial].

## How it works
**Inputs:** Simulation data (e.g., gas density, number density) structured as an AMR octree; camera parameters (position, direction, field of view); rendering mode (e.g., emission, max intensity); compositing rules (e.g., front-to-back alpha blending) [S1, unofficial].
**Outputs:** A 2D image (pixel colors and opacities) [S1, unofficial].

**Data Structures:**
*   `amr_volume`: An object containing the AMR hierarchy, per-level leaf hashes, and the global bounding box [S1, unofficial].
*   `per_level_hash`: A hash map for each refinement level, mapping leaf coordinates to leaf nodes. Each leaf is stored exactly once [S1, unofficial].
*   `leaf_node`: Contains active planes (defining which of the 8 corner values are active) and a reference to the brick (data storage) [S2, unofficial]. The cell size is derived from the refinement level, not stored in the leaf node itself.

**Steps:**
1.  **Construct Volume:** Create an `amr_volume` object from the simulation data. This builds the per-level hash of leaves [S1, unofficial].
2.  **Ray Casting:** For each pixel in the image, cast a ray from the camera through the scene [S1, unofficial].
3.  **Bounding Box Intersection:** Compute the ray's entry and exit distances against the global AMR bounding box to initialize the traversal parameter $t$ [G].
4.  **Traversal:** Traverse the AMR octree. The ray is advanced by the cell size of the current refinement level that covers the ray position [S1, unofficial].
5.  **Sampling:** Sample field values at the ray position [S1, unofficial].
    *   *De-blocking:* To avoid piecewise-constant artifacts (blockiness) from nearest-leaf sampling, use cross-level trilinear reconstruction [S1, unofficial]. This interpolates the 8 surrounding leaf values at the local cell spacing, each looked up finest-to-coarsest [S1, unofficial].
    *   *Active Corners:* Determine which of the 8 corner values are active based on the 6 active planes of the leaf, filling them from the brick stored in the leaf [S2, unofficial].
6.  **Accumulation:** Accumulate color and opacity using the selected mode and compositing rules [S1, unofficial].
7.  **Anti-Aliasing:** Apply supersampling (aa) if enabled [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z

def ray_aabb_intersect(origin, direction, min_b, max_b):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < min_b[i] or origin[i] > max_b[i]: return None, None
        else:
            t1 = (min_b[i] - origin[i]) / direction[i]
            t2 = (max_b[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min: return None, None
    return t_min, t_max

def render_amr_volume(amr_volume, camera_origin, right, up, width, height, ray_dir, smooth=True, aa=True):
    image = [[Vec3(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    step_x = right / width
    step_y = up / height
    
    t_min, t_max = ray_aabb_intersect(camera_origin, ray_dir, amr_volume.min_b, amr_volume.max_b)
    if t_min is None: return image
    
    for y in range(height):
        for x in range(width):
            ray_origin = camera_origin + step_x * x + step_y * y
            color = Vec3(0.0, 0.0, 0.0)
            opacity = 0.0
            t = t_min
            
            while t < t_max:
                pos = ray_origin + ray_dir * t
                leaf = find_leaf_in_hash(amr_volume, pos)
                if leaf is None:
                    t += 1e-6
                    continue
                
                step = leaf.level.cell_size
                
                if smooth:
                    surrounding = get_surrounding_leaves(amr_volume, pos, leaf)
                    vals = []
                    for s_leaf in surrounding:
                        corners = get_active_corners(s_leaf.active_planes, s_leaf.brick)
                        vals.append(interpolate_brick(corners, pos, s_leaf.level.cell_size))
                    val = trilinear_interpolate(vals, pos, step)
                else:
                    val = sample_nearest(leaf.brick, pos, leaf.active_planes, leaf.level.cell_size)
                
                contrib_color = Vec3(val, val, val)
                contrib_alpha = min(1.0, val * step)
                color = color * (1.0 - contrib_alpha) + contrib_color * contrib_alpha
                opacity += contrib_alpha * (1.0 - opacity)
                
                if opacity >= 1.0: break
                t += step
            
            if aa:
                aa_color = Vec3(0.0, 0.0, 0.0)
                for dy in (0, 1):
                    for dx in (0, 1):
                        sub_origin = ray_origin + step_x * (dx + 0.5) + step_y * (dy + 0.5)
                        sub_color, sub_opacity = march_ray(amr_volume, sub_origin, ray_dir, t_min, t_max)
                        aa_color = aa_color * (1.0 - sub_opacity) + Vec3(sub_color.x, sub_color.y, sub_color.z) * sub_opacity
                image[y][x] = aa_color
            else:
                image[y][x] = color
    return image

def march_ray(amr_volume, origin, direction, t_min, t_max):
    color = Vec3(0.0, 0.0, 0.0)
    opacity = 0.0
    t = t_min
    while t < t_max:
        pos = origin + direction * t
        leaf = find_leaf_in_hash(amr_volume, pos)
        if leaf is None:
            t += 1e-6
            continue
        step = leaf.level.cell_size
        val = sample_nearest(leaf.brick, pos, leaf.active_planes, step)
        c = Vec3(val, val, val)
        a = min(1.0, val * step)
        color = color * (1.0 - a) + c * a
        opacity += a * (1.0 - opacity)
        if opacity >= 1.0: break
        t += step
    return color, opacity

def find_leaf_in_hash(amr_volume, pos):
    for level in amr_volume.levels: # Finest to coarsest
        key = (math.floor(pos.x / level.cell_size), math.floor(pos.y / level.cell_size), math.floor(pos.z / level.cell_size))
        if key in level.hash: return level.hash[key]
    return None

def get_surrounding_leaves(amr_volume, pos, current_leaf):
    neighbors = []
    base_key = (math.floor(pos.x / current_leaf.level.cell_size),
                math.floor(pos.y / current_leaf.level.cell_size),
                math.floor(pos.z / current_leaf.level.cell_size))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                offset_key = (base_key[0]+dx, base_key[1]+dy, base_key[2]+dz)
                leaf = None
                for level in amr_volume.levels:
                    if offset_key in level.hash:
                        leaf = level.hash[offset_key]
                        break
                if leaf:
                    neighbors.append(leaf)
                else:
                    neighbors.append(current_leaf)
    return neighbors

def get_active_corners(active_planes, brick):
    return [brick[i] if is_corner_active(i, active_planes) else 0.0 for i in range(8)]

def interpolate_brick(corners, pos, cell_size):
    fx = (pos.x % cell_size) / cell_size
    fy = (pos.y % cell_size) / cell_size
    fz = (pos.z % cell_size) / cell_size
    return (corners[0]*(1-fx)*(1-fy)*(1-fz) + corners[1]*fx*(1-fy)*(1-fz) +
            corners[2]*(1-fx)*fy*(1-fz) + corners[3]*fx*fy*(1-fz) +
            corners[4]*(1-fx)*(1-fy)*fz + corners[5]*fx*(1-fy)*fz +
            corners[6]*(1-fx)*fy*fz + corners[7]*fx*fy*fz)

def trilinear_interpolate(vals, pos, step):
    fx = (pos.x % step) / step
    fy = (pos.y % step) / step
    fz = (pos.z % step) / step
    return (vals[0]*(1-fx)*(1-fy)*(1-fz) + vals[1]*fx*(1-fy)*(1-fz) +
            vals[2]*(1-fx)*fy*(1-fz) + vals[3]*fx*fy*(1-fz) +
            vals[4]*(1-fx)*(1-fy)*fz + vals[5]*fx*(1-fy)*fz +
            vals[6]*(1-fx)*fy*fz + vals[7]*fx*fy*fz)

def sample_nearest(brick, pos, active_planes, cell_size):
    idx = int(math.floor(pos.x / cell_size)) % 2 + 2*(int(math.floor(pos.y / cell_size)) % 2) + 4*(int(math.floor(pos.z / cell_size)) % 2)
    return brick[idx] if is_corner_active(idx, active_planes) else 0.0

def is_corner_active(idx, planes):
    return (planes & (1 << idx)) != 0
```

**Parameters:**
*   `smooth`: Boolean. Default `true`. Enables cross-level trilinear reconstruction to reduce blockiness [S1, unofficial].
*   `aa`: Boolean. Enables anti-aliasing via supersampling [S1, unofficial].
*   `subregion`: Optional. A subset of the AMR volume to render, used for zooming large simulations [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Blockiness:** Nearest-leaf sampling results in piecewise-constant fields, causing coarse cells to look blocky. Use `smooth=true` [S1, unofficial].
*   **Memory Blow-up:** Resampling to a uniform grid causes $(2^{l_{max}})^3$ memory blow-up. This method avoids it by storing leaves once [S1, unofficial].
*   **Active Planes:** Incorrect handling of active planes can lead to sampling invalid data. Ensure only active corners are filled from the brick [S2, unofficial].
*   **Ray Initialization:** Starting $t$ at zero without bounding box intersection causes immediate termination if the camera origin lies outside the simulation domain [G].

## Subtopics

### vtkAMRVolumeMapper
A mapper that directly maps the `vtkAMR` structure to OSPRay's internal AMR representation without resampling, using zero-copy memory sharing where possible [S2, unofficial]. Unlike previous ParaView handling which loaded data into `vtkAMR` and resampled it into a structured volume (incurring memory, time, and quality costs), this mapper avoids resampling [S2, unofficial]. It is integrated into VTK 7.1 and ParaView 5.0 [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Memory scales with the actual simulation data (number of leaves), not the bounding box [S1, unofficial].
*   Computational cost scales with the simulation data, as each ray steps by the local cell size [S1, unofficial].
*   Avoids the $(2^{l_{max}})^3$ memory blow-up associated with uniform grid resampling [S1, unofficial].

**Measured Performance:**
*   Evaluated on HPC resources including dual-socket workstations and Intel Xeon Phi "Knights Landing" nodes [S2, unofficial].
*   Results in little memory overhead compared to resampling methods [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Efficient memory usage for sparse data; native resolution; direct mapping to OSPRay [S2, unofficial].
*   **Limitations:** Potential for blockiness if smoothing is disabled [S1, unofficial]. Requires careful handling of active planes and cross-level interpolation [S1, unofficial][S2, unofficial].

**When to Use:**
*   Use for visualizing sparse, multi-resolution simulation data where memory efficiency and native resolution are critical [S1, unofficial][S2, unofficial].
*   Avoid if uniform grid resampling is acceptable and simplicity of implementation is prioritized over performance [S1, unofficial].

## Background
AMR Volume Ray-Casting originated from the need to visualize large-scale scientific simulations without the prohibitive memory costs of uniform grid resampling [S1, unofficial]. The technique was implemented in the Mera.jl library, with a 3-D volume ray-caster added to the core [S1, unofficial]. It was also integrated into the VTK/ParaView ecosystem via OSPRay, with `vtkAMRVolumeMapper` introduced in VTK 7.1 and ParaView 5.0 [S2, unofficial].

## Sources
[S1] feat(immersive): 3-D volume ray-caster in core Mera (public + tested) ( feat(immersive): 3-D volume ray-caster in core Mera (public + tested) (#260), https://github.com/ManuelBehrendt/Mera.jl/commit/46c844a80e044dbde2a0042ae8311fc407fa9517, fetched 2026-10-28 (unofficial)
[S2] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
