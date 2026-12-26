# Stipple Volume Rendering

Also called: Lu et al. Volume Stippling, Lu et al, Stipple Volume Renderer, The Stipple Volume Renderer, Volume Stippling, Volumetric Stippling, volume stipple renderer

## Overview
Stipple Volume Rendering is an interactive direct volume illustration technique that renders volumetric data as a collection of point primitives (stipples) to create a sketch-like, hand-drawn appearance [S2, S6]. It solves the problem of conveying complex 3D shape and internal structure in a concise, communicative manner suitable for medical education and data previewing [S5, unofficial][S6]. Unlike Image Space stippling which computes grey levels and generates points via Poisson distribution in screen space, Stipple Volume Rendering is an Object Space method that determines stipples per geometric primitive (voxel), allowing for direct feature enhancements like silhouette and boundary detection [S2][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume dataset (scalar field), camera parameters (view direction, near plane distance), and user-defined enhancement parameters [S6].
*   **Output:** A list of point primitives (stipples) with positions, sizes, and opacities/colors, rendered to the screen [S6].

**Data Structures:**
*   **Volume Data:** 3D array of scalar values, normalized during preprocessing [S6].
*   **Gradient Data:** 3D array of 3D vectors ($\nabla V$) and scalar magnitudes ($||\nabla V||$) [S6].
*   **Edge Field:** 3D array of scalar values derived from Laplacian of Gaussian (LoG) filtering [S2].
*   **Stipple List:** A pre-generated list of candidate stipple positions for each voxel, stored to ensure frame-to-frame coherence [S6].
*   **Silhouette Curves:** A list of line segments for voxels identified as silhouette edges [S6].

**Preprocessing (Viewpoint-Independent):**
1.  **Gradient Estimation:** Compute gradient magnitude and direction for each voxel using the method by Neumann et al. [16], which approximates the density function in a local neighborhood with a 3D regression hyperplane to minimize a 4D error function, providing smoothed data and accurate gradients [S6].
2.  **Edge Field Generation:** Apply a Laplacian of Gaussian (LoG) filter to the voxel data to identify features for enhancement [S2].
3.  **Resolution Adjustment:** Apply a simple box-filter to adjust the volume resolution so that the average projection of a voxel on the screen is at least $5 \times 5$ pixels [S6].
4.  **Calculate $N_{max}$:** Calculate the maximum number of stipples each voxel can contain based on screen projection:
    $$ N_{max} = k_{max} \frac{A_{vol}}{(X_{res} \cdot Y_{res} \cdot Z_{res})^{2/3}} $$
    Where $A_{vol}$ is the volume, $X_{res}, Y_{res}, Z_{res}$ are resolution dimensions, and $k_{max}$ is a constant [S6].
5.  **Initial Point Generation:** For voxels with gradient magnitude above a user-specified threshold, generate stipples near the gradient plane [S6]. Place stipples randomly around the voxel center, between two planes $p_1$ and $p_2$ parallel to the tangent plane $p_0$, separated by a user-chosen distance [S6]. Adjust point locations in this subvolume to be relatively equally spaced, approximating a Poisson disc distribution [S6]. Store the maximum number of stipples per voxel to avoid per-frame calculation and ensure frame-to-frame coherence [S6].

**Interactive Rendering Loop (Per Frame):**
1.  **Calculate Enhancement Factors:** For each voxel, calculate the total enhancement factor $T$ as the product of selected factors:
    $$ T = T_b \cdot T_s \cdot T_r \cdot T_d \cdot T_t \cdot T_l $$
    Each factor is normalized in $[0, 1]$. If an enhancement is not selected, its factor is excluded [S6].
2.  **Determine Point Count:** Calculate the number of stipples to draw for voxel $i$:
    $$ N_i = N_{max} \cdot T $$
    [S2, S6]
3.  **Select Stipples:** Select the first $N_i$ stipples from the pre-generated list for that voxel [S6].
4.  **Render:** Render the selected stipples as point primitives [S6]. Apply partial opacity to fade points and alleviate temporal aliasing [S6]. Render silhouette curves as line segments for identified voxels [S6].

**Enhancement Factors:**
*   **Boundary ($T_b$):**
    $$ T_b = v_i \cdot (k_{gc} + k_{gs} \cdot (||\nabla V_i||^{k_{ge}})) $$
    Where $v_i$ is the original voxel scalar value, $||\nabla V_i||$ is gradient magnitude, $k_{gc}$ controls direct influence, $k_{gs}$ indicates max boundary enhancement, and $k_{ge}$ controls sharpness [S6].
*   **Silhouette ($T_s$):**
    $$ T_s = 1 - (L \cdot \nabla V_i) $$
    Where $L$ is light direction and $\nabla V_i$ is gradient vector [S2]. Note: [S6] describes silhouette enhancement as placing highest concentration of stipples in areas oriented orthogonally to the view plane.
*   **Resolution ($T_r$):**
    $$ T_r = \left[ \frac{D_{near} + d_i}{D_{near} + d_0} \right]^{k_{re}} $$
    Where $D_{near}$ is near plane location, $d_i$ is distance from current volume location to near plane, $d_0$ is distance from initial volume location to near plane (reference), and $k_{re}$ controls rate of change. If $k_{re}=0$, no enhancement [S6].
*   **Distance ($T_d$):**
    $$ T_d = 1 + \left( \frac{z}{a} \right)^{k_{de}} $$
    Where $z$ is depth of current voxel, $a$ defines original distance range $(-a, a)$, and $k_{de}$ controls contribution of distance attenuation. $k_{de}$ can be negative or positive [S6].
*   **Interior Transparency ($T_t$):**
    $$ T_t = ||\nabla V_i||^{k_{te}} $$
    Where $||\nabla V_i||$ is gradient magnitude to the center of the volume, and $k_{te}$ controls falloff [S6]. Voxels with lower gradient magnitude become more transparent.
*   **Lighting ($T_l$):**
    $$ T_l = 1 - (L \cdot \nabla V_i) $$
    Where $L$ is light direction and $\nabla V_i$ is gradient vector [S2].

**Point Size:**
The basic point size of a voxel is calculated as:
$$ S_i = ||\nabla V_i|| \cdot S_{max} $$
[S6]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_volume(volume_data, k_max, threshold):
    """
    Preprocessing step performed once or when volume changes.
    """
    # 1. Gradient Estimation using Neumann et al. method
    # Approximates density function in local neighborhood with 3D regression hyperplane
    gradients = [compute_neumann_gradient(volume_data, i) for i in range(len(volume_data))]
    gradient_magnitudes = [sqrt(g.x**2 + g.y**2 + g.z**2) for g in gradients]
    
    # 2. Edge Field (LoG)
    edge_field = [apply_laplacian_of_gaussian(volume_data, i) for i in range(len(volume_data))]
    
    # 3. Resolution Adjustment (Box Filter)
    adjusted_volume = [apply_box_filter(volume_data, i) for i in range(len(volume_data))]
    
    # 4. Calculate N_max
    Avol = volume_data.volume
    Xres, Yres, Zres = volume_data.dimensions
    N_max = k_max * Avol / (Xres * Yres * Zres)**(2/3)
    
    # 5. Initial Point Generation
    stipple_lists = []
    for voxel_idx, voxel in enumerate(volume_data.voxels):
        if gradient_magnitudes[voxel_idx] > threshold:
            # Generate points between planes p1 and p2 parallel to tangent plane p0
            points = generate_poisson_disc_points(voxel.center, gradient_magnitudes[voxel_idx])
            # Adjust to be equally spaced in subvolume
            points = adjust_spacing(points)
            stipple_lists.append(points)
        else:
            stipple_lists.append([])
            
    return gradients, gradient_magnitudes, stipple_lists, N_max

def render_frame(gradients, gradient_magnitudes, stipple_lists, N_max, camera, params, edge_field):
    """
    Interactive rendering loop.
    """
    points_to_render = []
    lines_to_render = []
    
    enhancements = params.enhancements
    
    for voxel_idx, voxel in enumerate(volume_data.voxels):
        v_i = volume_data[voxel_idx]
        grad = gradients[voxel_idx]
        grad_mag = gradient_magnitudes[voxel_idx]
        
        T = 1.0
        
        if 'boundary' in enhancements:
            k_gc, k_gs, k_ge = params.k_boundary
            T_b = v_i * (k_gc + k_gs * (grad_mag ** k_ge))
            T *= T_b
            
        if 'silhouette' in enhancements:
            L = params.light_direction
            T_s = 1.0 - dot(L, grad)
            T *= T_s
            
        if 'resolution' in enhancements:
            D_near = camera.near_plane
            d_i = distance(voxel.center, camera.eye)
            d_0 = params.d_0
            k_re = params.k_resolution
            T_r = ((D_near + d_i) / (D_near + d_0)) ** k_re
            T *= T_r
            
        if 'distance' in enhancements:
            z = voxel.depth
            a = params.a
            k_de = params.k_distance
            T_d = 1.0 + (z / a) ** k_de
            T *= T_d
            
        if 'interior' in enhancements:
            k_te = params.k_interior
            T_t = grad_mag ** k_te
            T *= T_t
            
        if 'light' in enhancements:
            L = params.light_direction
            T_l = 1.0 - dot(L, grad)
            T *= T_l
            
        N_i = N_max * T
        N_i = int(round(N_i))
        
        candidate_points = stipple_lists[voxel_idx]
        selected_points = candidate_points[:N_i]
        
        for p in selected_points:
            S_max = params.S_max
            size = grad_mag * S_max
            points_to_render.append((p, size))
            
        if 'silhouette_curve' in enhancements:
            if is_silhouette_edge(voxel, edge_field, params):
                lines_to_render.append(get_silhouette_line(voxel))
                
    return points_to_render, lines_to_render

# Helper definitions
def compute_neumann_gradient(volume, idx):
    # Sources do not give the exact implementation of Neumann et al.'s 3D regression hyperplane method [S6].
    return [0.0, 0.0, 0.0]

def apply_laplacian_of_gaussian(volume, idx):
    # Sources do not give the exact implementation of the LoG filter [S2].
    return 0.0

def apply_box_filter(volume, idx):
    # Sources do not give the exact implementation of the box filter [S6].
    return 0.0

def generate_poisson_disc_points(center, mag):
    # Sources do not give the exact implementation of the Poisson disc approximation [S6].
    return []

def adjust_spacing(points):
    # Sources do not give the exact implementation of the spacing adjustment [S6].
    return points

def is_silhouette_edge(voxel, edge_field, params):
    # Sources do not give the exact implementation of the LoG-based silhouette detection [S3, unofficial].
    return False

def get_silhouette_line(voxel):
    # Sources do not give the exact implementation of the silhouette line generation [S6].
    return None
```

**Parameters:**
*   $k_{max}$: Constant for $N_{max}$ calculation [S6].
*   $k_{gc}, k_{gs}, k_{ge}$: Boundary enhancement parameters. Default: $k_{gc}=0.39, k_{gs}=0.51, k_{ge}=1.0$ [S6].
*   $k_{sc}, k_{ss}, k_{se}$: Boundary and silhouette enhancement parameters. Default: $k_{sc}=0.279, k_{ss}=0.45, k_{se}=1.11$ [S6].
*   $k_{re}$: Resolution enhancement rate [S6].
*   $k_{de}$: Distance attenuation degree [S6].
*   $k_{te}$: Interior transparency falloff [S6].
*   Brightness and contrast: Configurable interactively [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Data:** Noisy volume data can create problems with gradient accuracy, affecting feature enhancements like lighting [S3, unofficial][S6].
*   **Temporal Aliasing:** Occurs during rotation near silhouette edges and illuminated boundaries as new points are added. Alleviated by partial opacity point rendering [S6].
*   **Silhouette Detection:** Approximates surface normal using volume gradient direction. Can be inaccurate in noisy regions [S2, S6].
*   **Performance Bottleneck:** Searching 3x3x3 subspace for silhouette detection is slow. Use LoG-based detection instead [S3, unofficial].

## Subtopics

### Hardware Acceleration via Vertex Programs
A proposed optimization to move feature enhancements onto the graphics card, avoiding expensive vertex downloads [S6]. Preprocessed points are stored as display lists or vertex arrays in GPU memory [S6]. Vertex programs evaluate enhancement thresholds; if a vertex falls below the threshold, its coordinates are modified to an off-screen position to cull it [S6]. This is suitable because the system uses vertices rather than polygons, allowing simple thresholding formulae to be implemented directly [S6]. However, this culling technique is not generally possible for polygons due to lack of connectivity information in vertex programs [S6].

### Flow Illustration via Stippling
An application of volume stippling to flow data, where flow features (critical points, vortices, etc.) are conveyed with simple strokes, avoiding high-gradient boundary emphasis [S5, unofficial]. Flow data often lacks high gradients, so boundaries are not the main concern [S5, unofficial]. Instead, flow features are conveyed with a few simple strokes [S5, unofficial]. Feature identification involves identifying vortices, sources, and sinks [S5, unofficial]. Stipple generation may use silhouette curves and contouring transfer functions to show major structures [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing is viewpoint-independent and performed once or when volume changes [S6]. Interactive rendering is $O(N)$ where $N$ is the number of voxels, with constant factor overhead for enhancement calculations [S5, unofficial].
*   **Memory Complexity:** Requires storage for volume data, gradients, edge field, and pre-generated stipple lists [S6]. Total points range from 5,000 to 2,000,000 [S6].
*   **Measured Performance:** Tested on Dual processor Intel Xeon 2.00 GHz with Geforce 3 Ti 500 [S6]. Frame rates vary by dataset and enhancement combination [S6]. For example, 'iron' (64x64x64) renders at 30.0 fps (stipples only) and 29.9 fps (both). 'bonsai' (256x256x256) renders at 4.3 fps (stipples only) and 3.9 fps (both) [S6].
*   **Strengths:** Interactive preview, concise representation, good for initial investigation and medical education, frame-to-frame coherence [S6].
*   **Limitations:** Temporal aliasing near edges [S6].
*   **When to Use:** Initial volume investigation, data previewing, medical education/teaching anatomy [S6].

## Background
Stipple Volume Rendering was introduced by Lu et al. in "The Stipple Volume Renderer" (IEEE TVCG 2003) [S2, S6]. It is part of the broader field of Non-Photorealistic Rendering (NPR) for volume visualization, aiming to simulate hand-drawn illustration techniques to express information succinctly and communicatively [S6]. It builds on principles from technical illustration and artistic stipple drawing [S6].

## Sources
[S1] GPU-based Particle Systems for Illustrative Volume Rendering, https://doi.org/10.2312/vg/vg-pbg08/089-096, fetched 2026-10-26
[S2] Volume illustration for medicine and flows, https://doi.org/10.1145/1185657.1185694, fetched 2026-10-28
[S3] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S4] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S5] Illustrative Visualization for Medicine and Science, https://doi.org/10.2312/egt.20061068, fetched 2026-10-26 (unofficial)
[S6] PDF Non-Photorealistic Volume Rendering Using Stippling Techniques, https://www.csee.umbc.edu/~rheingan/pubs/vis_stipple.pdf, fetched 2026-10-27
