# Epipolar Sampling with 1D Min/Max Binary Tree Optimization

Also called: 1D min/max tree acceleration, Epipolar light shafts

## Overview
This method accelerates the calculation of the inscattering integral for volumetric light shafts by casting rays through an epipolar plane defined by the camera and light direction [S1, unofficial]. It utilizes 1D min/max binary trees constructed from shadow map slices to skip large lit or shadowed regions during ray marching, significantly reducing the number of shadow tests required [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Camera position $\mathbf{C}$, view and projection matrices, light position (spot) or direction (directional), light transform matrix, shadow map resolution, depth buffer, and camera-space $z$ texture [S1, unofficial].
**Outputs:** Inscaattered light color for each screen pixel [S1, unofficial].

### Data Structures
*   **Interpolation Source Texture:** An auxiliary two-channel integer texture storing indices of the two closest ray-marching samples from the same slice for inscattered light interpolation [S1, unofficial].
*   **Shared Memory Array:** A 1-bit flag array packed as 32-bit unsigned integers indicating discontinuities between adjacent samples in a ray section [S1, unofficial].
*   **1D Min/Max Binary Tree:** For each epipolar slice, a binary tree where leaves store depth values from the shadow map, and internal nodes store the minimum and maximum depth values of their children [S1, unofficial].

### Steps

1.  **Reconstruct Camera-Space Z:**
    Reconstruct the camera-space $z$ coordinate from the non-linear depth buffer because $z$ can be safely interpolated linearly, whereas depth cannot [S1, unofficial].

2.  **Compute Epipolar Slice Geometry:**
    For each epipolar slice, determine the slice origin $\mathbf{O}$ and direction $\mathbf{D}$ in shadow map UV coordinates [S1, unofficial].
    *   Define the epipolar plane normal $\mathbf{N}$ using two vectors in the plane: $\mathbf{S}_0$ (direction from camera to light source) and $\mathbf{S}_1$ (vector from camera to the epipolar slice exit point in world space) [S1, unofficial].
        $$ \mathbf{N} = \text{cross}(\mathbf{S}_1, \mathbf{S}_0) $$
    *   Compute the slice direction $\mathbf{D}$ as the cross product of $\mathbf{N}$ and the shadow map plane normal $\mathbf{N}_{\text{shadow}}$, since $\mathbf{D}$ lies in both planes [S1, unofficial].
        $$ \mathbf{D} = \text{cross}(\mathbf{N}, \mathbf{N}_{\text{shadow}}) $$
    *   **Directional Light Origin:** Transform the camera world position $\mathbf{C}$ with the shadow map transform matrix to get $\mathbf{O}$ [S1, unofficial].
    *   **Spot Light Origin:** If the camera is outside the light cone, find a point $\mathbf{P}_0$ on the ray, compute intersections with the light cone, and set $\mathbf{O} = \mathbf{P}_0 + t_{\min} \cdot \mathbf{D}$ [S1, unofficial]. If inside the cone, $\mathbf{O}$ is the projection of the camera position onto the shadow map plane [S1, unofficial].
    *   Transform $\mathbf{O}$ and $\mathbf{D}$ to shadow map UV coordinates using the light transform matrix [S1, unofficial].

3.  **Render Epipolar Coordinates:**
    Cast an epipolar line through each screen pixel to compute the location in the epipolar texture [S1, unofficial]. Account for pixel attribute interpolation bias: the outermost visible screen pixels are biased by 0.5 pixel size inwards, so exit points must be located on a shrunk screen boundary [S1, unofficial].
    $$ x_{\text{exit}} \in \left[-1 + \frac{1}{W}, 1 - \frac{1}{W}\right], \quad y_{\text{exit}} \in \left[-1 + \frac{1}{H}, 1 - \frac{1}{H}\right] $$
    where $W$ and $H$ are the viewport width and height [S1, unofficial]. Render a 1D texture containing enter and exit points for each epipolar slice, along with camera-space $z$, into epipolar coordinates, setting up a depth-stencil buffer to mark valid samples [S1, unofficial].

4.  **Construct 1D Min/Max Binary Trees:**
    Use a flip/flop rendering approach with two textures alternately as source and destination [S1, unofficial].
    *   **Level 0 (Leaves):** Initialize the first level using the shadow map [S1, unofficial]. Use a `Gather()` instruction to load four samples for PCF filtering, computing conservative minimum and maximum values to guarantee identical results to visiting all texels [S1, unofficial].
    *   **Higher Levels:** Construct coarse tree levels by loading two min/max values from the corresponding nodes at the next finer level [S1, unofficial]. Full binary trees are not constructed because it is very unlikely that coarse levels could be reached [S1, unofficial].

5.  **Detect Depth Breaks:**
    Execute a compute shader where each thread group processes one ray section between two neighboring samples, and each thread processes one sample [S1, unofficial]. Populate the shared-memory array with 1-bit flags indicating discontinuities between adjacent samples, packed as 32-bit uints [S1, unofficial]. Identify interpolation source samples using `firstbitlow()` and `firstbithigh()` intrinsic functions that return the bit position of the first non-zero bit starting from the lowest and highest order bits, respectively [S1, unofficial]. Mark ray marching samples in the stencil buffer [S1, unofficial].

6.  **Ray Marching with 1D Min/Max Optimization:**
    For each epipolar slice, march along the ray direction $\mathbf{D}$ starting from $\mathbf{O}$ [S1, unofficial]. For each ray section:
    *   Let $d_{\max}$ be the maximum depth at the ends of the current ray section [S1, unofficial].
    *   Let $d_{\min}$ be the minimum depth at the ends of the current ray section [S1, unofficial].
    *   Query the 1D min/max binary tree for the current slice [S1, unofficial].
    *   **Skip Lit Regions:** If $d_{\max} < \text{tree\_min}$, the section is completely lit [S1, unofficial].
    *   **Skip Shadowed Regions:** If $d_{\min} > \text{tree\_max}$, the section is fully in shadow and can be skipped [S1, unofficial].
    *   **Refine:** If neither condition is true, repeat the test at the next finer tree level [S1, unofficial].
    *   If the leaf level is reached, perform a direct shadow test against the raw shadow map [G].

7.  **Interpolate Inscaattered Light:**
    Compute initial inscattering for ray-marched samples [S1, unofficial]. For samples marked for interpolation, use the Interpolation Source Texture to linearly interpolate inscattering between the two closest ray-marching samples from the same slice [S1, unofficial]. Transform inscattering from epipolar to rectangular coordinates using epipolar and rectangular camera-space $z$ textures to compute bilateral weights [S1, unofficial].

8.  **Fix-up Pass:**
    Pixels marked in the stencil buffer (those that could not be interpolated or had no appropriate samples) undergo an additional ray marching pass using fewer steps and no 1D min/max optimization [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_camera_z(depth_buffer, inv_proj_matrix):
    # Reconstruct camera-space z from non-linear depth buffer [S1, unofficial]
    pass # Inverse projection matrix multiplication [G]

def compute_slice_geometry(camera_pos, light_params, shadow_map_transform, shadow_plane_normal, is_directional, camera_inside_cone):
    # S0: Camera to Light direction [S1, unofficial]
    if is_directional:
        S0 = normalize([-v for v in light_params])
    else:
        S0 = normalize([light_params[i] - camera_pos[i] for i in range(3)])
    
    # S1: Camera to Exit Point (precomputed from screen coordinates) [S1, unofficial]
    N = cross(S1, S0) [S1, unofficial]
    D = cross(N, shadow_plane_normal) [S1, unofficial]
    
    # Origin O calculation depends on light type and camera position [S1, unofficial]
    if camera_inside_cone:
        O = multiply_matrix_vector(shadow_map_transform, append_1(camera_pos))
    else:
        P0 = camera_pos
        t_min = intersect_ray_cone(P0, D, light_params) # Standard ray-cone intersection logic [G]
        O = [P0[i] + t_min * D[i] for i in range(3)]
        O = multiply_matrix_vector(shadow_map_transform, append_1(O))
        
    D_uv = multiply_matrix_vector(shadow_map_transform, append_0(D))
    return O[:2], D_uv[:2]

def build_min_max_tree_flip_flop(shadow_map, levels):
    # Use flip/flop rendering with two textures alternately as source and destination [S1, unofficial]
    # Level 0 (Leaves): Initialize the first level using the shadow map [S1, unofficial]
    # Use Gather() instruction to load four samples for PCF filtering, computing conservative min/max [S1, unofficial]
    # Higher Levels: Construct coarse tree levels by loading two min/max values from the corresponding nodes at the next finer level [S1, unofficial]
    # Full binary trees are not constructed because it is very unlikely that coarse levels could be reached [S1, unofficial]
    pass

def detect_depth_breaks_compute_shader(ray_sections):
    # Each thread group processes one ray section between two neighboring samples [S1, unofficial]
    # Each thread processes one sample [S1, unofficial]
    # Populate shared-memory array with 1-bit flags indicating discontinuities between adjacent samples, packed as 32-bit uints [S1, unofficial]
    # Identify interpolation source samples using firstbitlow() and firstbithigh() intrinsic functions [S1, unofficial]
    # Mark ray marching samples in the stencil buffer [S1, unofficial]
    pass

def ray_march_with_min_max_tree(O_uv, D_uv, min_max_tree, camera_z):
    # March along ray direction D starting from O [S1, unofficial]
    for each ray section:
        d_max = max(depth at ends of current ray section) [S1, unofficial]
        d_min = min(depth at ends of current ray section) [S1, unofficial]
        tree_min, tree_max = query_min_max_tree(min_max_tree) [S1, unofficial]
        
        if d_max < tree_min:
            # Section is completely lit [S1, unofficial]
            accumulate_light()
        elif d_min > tree_max:
            # Section is fully in shadow and can be skipped [S1, unofficial]
            pass
        else:
            # Repeat the test at the next finer tree level [S1, unofficial]
            pass
        # If leaf level is reached, perform a direct shadow test against the raw shadow map [G]
        pass

def interpolate_inscattering(interpolation_source_texture, epipolar_z, rectangular_z):
    # Compute initial inscattering for ray-marched samples [S1, unofficial]
    # For marked samples, linearly interpolate inscattering between the two closest ray-marching samples from the same slice [S1, unofficial]
    # Transform inscattering from epipolar to rectangular coordinates using epipolar and rectangular camera-space z textures to compute bilateral weights [S1, unofficial]
    pass

def fix_up_pass(stencil_buffer):
    # Pixels marked in the stencil buffer undergo an additional ray marching pass using fewer steps and no 1D min/max optimization [S1, unofficial]
    pass

# Standard helper definitions [G]
def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return [x/length for x in v]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def multiply_matrix_vector(M, v):
    return [sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M))]

def append_1(v): return v + [1.0]
def append_0(v): return v + [0.0]

def intersect_ray_cone(origin, direction, light_params):
    # Standard ray-cone intersection logic [G]
    return 0.0

def accumulate_light(): pass
def accumulate_shadow(): pass
def sample_shadow_map(uv): return 0.5
```

### Parameters
*   **Viewport Shrinkage:** The exit points of epipolar lines must be located on a shrunk screen boundary to account for pixel center interpolation bias. The shrinkage factor is $1/W$ and $1/H$ for width and height respectively [S1, unofficial].
*   **Shadow Map Resolution:** Affects the granularity of the 1D min/max tree. 4k x 4k is cited as a high-performance setting [S1, unofficial].
*   **Quality Profiles:** Trade-offs between sample count and smoothing [S1, unofficial]. High quality uses more samples; high performance uses fewer, potentially causing artifacts near the light source [S1, unofficial].

### Edge Cases and Pitfalls
*   **Pixel Attribute Interpolation Bias:** Ignoring the 0.5 pixel size bias causes inefficient sample distribution and inaccurate interpolation, leading to more pixels requiring the fix-up pass [S1, unofficial].
*   **Spot Light Camera Position:** If the camera is behind or on the light projection plane, the simple directional light origin method fails [S1, unofficial]. The universal solution involving cone intersection must be used [S1, unofficial].
*   **Colored Light Shafts:** The min/max optimization is less efficient because lit regions cannot be skipped; they must be traversed with a fine step [S1, unofficial]. However, performance remains high (>100 fps) [S1, unofficial].
*   **No Appropriate Samples:** If no appropriate samples exist for bilateral filtering, the pixel is marked in the stencil buffer and processed with a fallback ray marching pass [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The 1D min/max tree allows skipping large regions, reducing shadow test overhead per sample [S1, unofficial]. Depth break detection is up to 6x faster than direct implementation for long steps [S1, unofficial].
*   **Memory Complexity:** Requires auxiliary textures for epipolar coordinates, camera-space $z$, interpolation sources, and the min/max trees [S1, unofficial]. Memory usage is approximately 5.5 MB on mobile GPUs [S1, unofficial].
*   **Performance:**
    *   **Mobile GPU (Nvidia):** 5.38 ms with 5.5 MB memory [S1, unofficial].
    *   **Integrated GPU (Intel HD):** 8.85 ms, maintaining interactive frame rates [S1, unofficial].
    *   **Discrete GPU (Nvidia):** Less than 3.4 ms total processing time for a specific scene; just above 4 ms for a 4k x 4k shadow map with directional light [S1, unofficial].
    *   **Spot Light Acceleration:** Without 1D min/max tree, ray marching time is 3.3x higher and total frame time is 2x higher [S1, unofficial].
*   **Strengths:** Fully post-processing, suitable for a wide range of hardware, supports colored light shafts, and provides significant speedups over brute force ray marching [S1, unofficial].
*   **Limitations:** Less efficient for colored light shafts due to inability to skip lit regions. Requires careful handling of camera positions relative to spot lights [S1, unofficial].

## Background
This technique was developed to accelerate inscattering integral calculations for light shafts, building on the observation that all camera rays in an epipolar slice share the same plane [S1, unofficial]. The concept of using 1D min/max binary trees for epipolar slices was first recognized by Chen et al. [S1, unofficial]. The implementation uses a flip/flop rendering approach with two textures for tree construction due to better GPU utilization compared to compute shaders, while depth discontinuity detection is implemented with a compute shader [S1, unofficial].

## Sources
[S1] High-Performance Light Scattering Rendering, https://www.scribd.com/document/748135031/822368Yusov-Egor-Practical-Implementation-of-Light, fetched 2026-10-29 (unofficial)
