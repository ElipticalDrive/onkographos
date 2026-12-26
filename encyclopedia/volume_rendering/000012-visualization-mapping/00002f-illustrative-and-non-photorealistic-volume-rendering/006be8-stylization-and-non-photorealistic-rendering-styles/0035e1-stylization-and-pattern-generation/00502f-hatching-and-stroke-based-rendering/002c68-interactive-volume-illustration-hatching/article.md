# Interactive Volume Illustration (Hatching)

Also called: Hatching, Object space hatching, Stroke-based volume rendering, Two-Pass Hatching Rendering

## Overview
Interactive Volume Illustration (Hatching) is an object-space non-photorealistic rendering technique that simulates free-hand line art drawing to illustrate volumetric data sets [S2, unofficial]. It solves the problem of conveying surface shape and spatial structure in volume data by tracing hatches as polylines along principal curvature directions or fixed vectors, which are then composited with direct volume rendering (DVR) [S1][S3, unofficial]. Unlike texture-based stamping [Texture and Stamp-Based Rendering](22463-texture-and-stamp-based-rendering.md), this method generates explicit geometric line primitives in object space, allowing for hardware-accelerated line rendering and interactive adjustment of stroke appearance [S2, unofficial]. It builds on the principles of illustrative volume rendering [Hatching and Stroke-based Rendering](14156-hatching-and-stroke-based-rendering.md).

## How it works
The method operates in two main phases: stroke generation (preprocessing or run-time) and two-pass rendering [S2, unofficial].

### Inputs and Outputs
*   **Input:** 3D scalar volume data $V(x,y,z)$, view vector $\mathbf{V}$, light direction $\mathbf{L}$, user-defined fixed direction $\mathbf{s}_T$, smoothing weight $w_T$, and flatness threshold $\epsilon$ [S1][S2, unofficial].
*   **Output:** A set of line-strip primitives (hatches) and a rendered image combining these strokes with the volume [S1][S2, unofficial].

### Data Structures
*   **Seed Points:** A set of 3D positions $\{p_j\}$ selected from the volume to represent iso-surfaces [S2, unofficial].
*   **Stroke Primitives:** Stored as line strips in a texture buffer or vertex buffer [S1]. Each stroke consists of a sequence of vertices [S1].
*   **Memory:** At most one-eighth of the memory consumed by the volume data set is required to store the selected strokes [S2, unofficial].

### Step 1: Curvature Estimation
Principal curvature directions are computed from the volume data [S1].
1.  Reconstruct partial derivatives from the volume data using fast cubic B-spline filtering [S1].
2.  Compute principal curvature magnitudes $\kappa_1, \kappa_2$ and the shape index $s$ at each point [S1].
    $$ s = \frac{2}{\pi} \arctan \left( \frac{\kappa_1 + \kappa_2}{\kappa_2 - \kappa_1} \right) $$
    where $\kappa_1 \ge \kappa_2$ and $|\kappa_1| + |\kappa_2| > 0$ [S1].
3.  Compute surface reliability $\rho(\kappa_1, \kappa_2)$ to determine if the local curvature is suitable for hatching [S1]:
    $$ \rho(\kappa_1, \kappa_2) = \begin{cases} 0 & \text{if } |\kappa_1| < \epsilon \text{ and } |\kappa_2| < \epsilon \\ 1 - \left| 2 \left( |s| - \frac{1}{2} \right) \right| & \text{otherwise} \end{cases} $$
    Here $\epsilon$ defines which nearly flat surfaces are considered flat [S1].

### Step 2: Seed Point Selection
Seed points are selected at run-time to represent iso-surfaces [S2, unofficial]. This data-driven selection ensures an optimal number of points, minimizing memory and generation time [S2, unofficial].

### Step 3: Hatch Tracing and Smoothing
Hatches are traced as polylines starting from seed points [S1]. To avoid messy results when the main curvature direction is not robustly defined, the curvature field is smoothed on the GPU [S1].
1.  For a particle $p_j$ with main principal curvature direction $\mathbf{\kappa}_{1j}$, compute the smoothed direction $\mathbf{s}_i$ using a weighted average of neighbors $p_j$ in the neighborhood [S1]:
    $$ \mathbf{s}_i = w_T \frac{\sum_j \rho_j \mathbf{\kappa}_{1j}}{\sum_j \rho_j} + (1 - w_T) \mathbf{s}_T $$
2.  Compute the trace reliability weight $w_T$ [S1]:
    $$ w_T = \frac{\sum_j \rho_j}{\sum_j 1} $$
    If $w_T$ is low (unreliable curvature), the hatch follows the user-defined fixed direction $\mathbf{s}_T$ [S1].
3.  Trace the hatch along $\mathbf{s}_i$ by projecting the direction to the tangent plane and generating vertices [S1]. The hatch is represented by line-strip primitives [S1].
4.  **Cross-hatch Generation:** For each seed, compute the dot product between the surface normal $\mathbf{N}$ and light direction $\mathbf{L}$ [S2, unofficial]. If the angle exceeds a constant threshold, generate an additional cross-hatch stroke along the minimal curvature direction [S2, unofficial]. These cross-hatches are shorter than the initial strokes [S2, unofficial].

### Step 4: Rendering (Two-Pass)
1.  **Pass 1 (Hatching):** Render the hatching strokes as line strips [S2, unofficial].
    *   Enable depth test and update the depth buffer [S2, unofficial].
    *   Illuminate using stored gradients. Apply an anisotropic shading model for lines [S2, unofficial].
    *   Determine front/back facing using surface normal $\mathbf{N}$ and view vector $\mathbf{V}$ [S2, unofficial].
    *   Interpolate color contributions based on $\mathbf{N} \cdot \mathbf{V}$ in the per-fragment shader [S2, unofficial]. Optionally add a self-shadowing term [S2, unofficial].
    *   Color front-facing lines differently from back-facing lines to convey spatial position (e.g., blue vs. yellow) [S2, unofficial].
2.  **Pass 2 (Volume):** Render the volumetric data set using 3D texture maps (DVR) [S2, unofficial].
    *   Render transparent volume structures back-to-front without changing OpenGL state [S2, unofficial].
    *   Use depth-test and alpha-blending to merge transparent/opaque regions with hatches [S2, unofficial].
    *   **Opaque Iso-surface Handling:** To ensure only hatches in front of the iso-surface remain visible for opaque rendering, write white color to the frame buffer after rendering hatches, then render the volume with alpha/depth test [S2, unofficial]. This keeps only hatches drawn in front of the iso-surface visible [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_hatches(volume_data, seed_points, fixed_direction, smoothing_weight, epsilon, light_direction):
    strokes = []
    step_size = 1.0  # Normalized step size for tracing
    
    for seed in seed_points:
        hatch_vertices = [seed]
        current_pos = seed
        normal = compute_normal(current_pos, volume_data)
        
        # Trace initial hatch
        for segment in range(10):  # Average 10 segments per stroke [S2, unofficial]
            # Get principal curvature direction and reliability for current particle
            k1_vec, rho = compute_curvature_and_reliability(current_pos, epsilon)
            
            # Smooth direction using weighted average of neighbors [S1]
            neighbors = get_neighborhood_particles(current_pos)
            sum_k1 = [0.0, 0.0, 0.0]
            sum_rho = 0.0
            for p in neighbors:
                nk1, nrho = compute_curvature_and_reliability(p, epsilon)
                sum_k1 = [sum_k1[i] + nrho * nk1[i] for i in range(3)]
                sum_rho += nrho
            
            w_T = sum_rho / len(neighbors) if neighbors else 0.0
            avg_k1 = [sum_k1[i] / sum_rho if sum_rho > 0 else 0.0 for i in range(3)]
            smoothed_dir = [w_T * avg_k1[i] + (1.0 - w_T) * fixed_direction[i] for i in range(3)]
            
            # Project to tangent plane and step [S1]
            tangent_dir = project_to_tangent_plane(smoothed_dir, normal)
            next_pos = [current_pos[i] + tangent_dir[i] * step_size for i in range(3)]
            hatch_vertices.append(next_pos)
            current_pos = next_pos
            normal = compute_normal(current_pos, volume_data)
            
        strokes.append(hatch_vertices)
        
        # Cross-hatch generation [S2, unofficial]
        dot_prod = dot_product(compute_normal(seed, volume_data), light_direction)
        if dot_prod < threshold_angle:
            cross_hatch_vertices = [seed]
            k_min = get_minimal_curvature_direction(seed, volume_data)
            for segment in range(5):  # Shorter than initial strokes [S2, unofficial]
                next_pos = [cross_hatch_vertices[-1][i] + k_min[i] * step_size for i in range(3)]
                cross_hatch_vertices.append(next_pos)
            strokes.append(cross_hatch_vertices)
            
    return strokes

def render_hatches_and_volume(strokes, volume_data, view_vector, light_direction):
    # Pass 1: Render Hatching [S2, unofficial]
    enable_depth_test()
    clear_depth_buffer()
    
    for stroke in strokes:
        is_front_facing = dot_product(stroke.normal, view_vector) > 0
        # Anisotropic shading for lines [S2, unofficial]
        color = compute_anisotropic_line_color(stroke, light_direction, is_front_facing)
        draw_line_strip(stroke.vertices, color)
        
    # Pass 2: Render Volume [S2, unofficial]
    # Render transparent volume structures back-to-front without changing OpenGL state [S2, unofficial]
    render_volume_dvr(volume_data, view_vector, light_direction)
    
    # Opaque iso-surface handling: write white to frame buffer to keep only hatches in front [S2, unofficial]
    # This is handled by the renderer's depth/alpha test combination during re-sampling [S2, unofficial]

# Helper definitions (standard operations or simple implementations)
def compute_normal(pos, volume_data):
    # Compute gradient from volume data and normalize [G]
    grad = [
        volume_data[pos[0]+1, pos[1], pos[2]] - volume_data[pos[0]-1, pos[1], pos[2]],
        volume_data[pos[0], pos[1]+1, pos[2]] - volume_data[pos[0], pos[1]-1, pos[2]],
        volume_data[pos[0], pos[1], pos[2]+1] - volume_data[pos[0], pos[1], pos[2]-1]
    ]
    mag = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
    return [g / mag for g in grad] if mag > 0 else [0.0, 0.0, 1.0]

def compute_curvature_and_reliability(pos, epsilon):
    # Reconstruct derivatives using cubic B-spline filtering [S1]
    # Compute principal curvature magnitudes k1, k2 and shape index s [S1]
    k1, k2 = compute_principal_curvatures(pos)
    s = (2.0 / 3.14159) * atan2((k1 + k2), (k2 - k1))
    if abs(k1) < epsilon and abs(k2) < epsilon:
        rho = 0.0
    else:
        rho = 1.0 - abs(2.0 * (abs(s) - 0.5))
    # Return main principal curvature direction (assumed aligned with k1) and reliability [S1]
    k1_vec = [1.0, 0.0, 0.0] # Placeholder for actual eigenvector computation [G]
    return k1_vec, rho

def get_neighborhood_particles(pos):
    # Return particles within a fixed radius or grid neighborhood [G]
    return [p for p in all_particles if distance(p, pos) < neighborhood_radius]

def project_to_tangent_plane(direction, normal):
    # direction - (direction . normal) * normal [G]
    dot_val = dot_product(direction, normal)
    return [direction[i] - dot_val * normal[i] for i in range(3)]

def compute_anisotropic_line_color(stroke, light_dir, is_front_facing):
    # Map N.V to 2D lookup textures for diffuse/specular color [S2, unofficial]
    # Optionally add self-shadowing term [S2, unofficial]
    # Interpolate color contributions based on N.V in per-fragment shader [S2, unofficial]
    return [1.0, 1.0, 1.0]  # Standard RGB white [G]

def render_volume_dvr(volume_data, view_vector, light_dir):
    # Standard 3D texture map re-sampling with alpha/depth test [S2, unofficial]
    pass

def enable_depth_test(): pass
def clear_depth_buffer(): pass
def draw_line_strip(vertices, color): pass
def dot_product(v1, v2): return sum(a*b for a,b in zip(v1, v2))
def distance(p1, p2): return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5
def compute_principal_curvatures(pos): return 1.0, 0.5 # Placeholder for B-spline derivative computation [S1]
def get_minimal_curvature_direction(pos, volume_data): return [0.0, 1.0, 0.0] # Placeholder for eigenvector of k2 [G]
```

### Parameters
*   $\epsilon$: Parameter defining which nearly flat surfaces are considered flat [S1].
*   $w_T$: Smoothing weight (trace reliability weight) [S1].
*   $\mathbf{s}_T$: User-defined fixed direction [S1].
*   Threshold Angle: Constant for cross-hatch generation [S2, unofficial].
*   Viewport Resolution: 600x600 pixels (in examples) [S2, unofficial].

### Edge Cases and Pitfalls
*   **Unrobust Curvature:** Directly tracing along principal curvature directions yields messy results when the main direction is not robustly defined. Smoothing is required [S1].
*   **Occlusion:** To ensure only hatches in front of the iso-surface remain visible for opaque rendering, specific frame buffer handling (writing white) is required [S2, unofficial].
*   **Intersections:** Long hatch strokes may intersect if traced based solely on smoothed curvature directions [S1].

## Subtopics

### Object-space hatching lines
A non-photorealistic technique combining line drawings with direct volume rendering (DVR) by placing hatching lines along principal curvature directions of structures before compositing with the volume model [S3, unofficial]. It differs from image-space silhouette extraction by computing silhouettes and hatches per-fragment for volumetric data using normal maps and view vectors [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing (curvature estimation and octree construction) takes approximately 1.3 minutes for a $256^3$ volume dataset [S2, unofficial]. Seed placement takes 0.5 to 4 seconds [S2, unofficial].
*   **Memory Complexity:** At most one-eighth of the memory consumed by the volume data set is required to store the selected strokes [S2, unofficial].
*   **Performance:** Rendering performance is 4 to 8 fps for various datasets (engine block, hydrogen molecule, iron protein, aneurysm, human foot, human skull) on a 600x600 viewport [S2, unofficial]. Toon shader performance is about 7 fps [S2, unofficial].
*   **Strengths:** Interactive, hardware-assisted, minimizes memory usage via data-driven seed selection, conveys shape and spatial structure effectively [S2, unofficial].
*   **Limitations:** Requires curvature estimation which can be noisy; messy results if smoothing is insufficient; limited to object-space generation (not view-dependent stroke placement) [S1][S2, unofficial].

## Background
The method was introduced by van Pelt et al. [S1] and independently by another group [S2, unofficial]. The curvature estimation uses fast cubic B-spline filtering originally presented by Sigg and Hadwiger [SH05] [S1]. The shape index $s$ was introduced by Koenderink and Van Doorn [KvD92] [S1]. It builds on the principles of illustrative volume rendering, aiming to simulate free-hand line art drawing suitable for generating technical illustrations and sketches [S2, unofficial].

## Sources
[S1] GPU-based Particle Systems for Illustrative Volume Rendering, https://doi.org/10.2312/vg/vg-pbg08/089-096, fetched 2026-10-26
[S2] Interactive volume illustration, https://openalex.org/W2147354080, fetched 2026-10-27 (unofficial)
[S3] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
