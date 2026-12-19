# Light Propagation Volumes

Also called: Cascaded Light Propagation Volumes, LPV Compute Pipeline, LPV Propagation, Real-time Volumetric Radiance Propagation, Voxel-based Global Illumination

## Overview
Light Propagation Volumes (LPV) is a real-time global illumination technique that approximates first-bounce indirect lighting by discretizing the scene into a 3D grid of voxels, where each voxel stores a directional distribution of radiance encoded as Spherical Harmonics (SH) [S1, unofficial][S5]. It solves the problem of dynamic indirect lighting and color bleeding in real-time engines by injecting light from Reflective Shadow Maps (RSM) into the volume and propagating it through neighbor interactions, avoiding the high cost of full path tracing or static lightmaps [S2, unofficial][S4, unofficial]. Unlike Voxel Cone Tracing, which uses cone-based ray marching for specular reflections and soft shadows at higher performance cost, LPV focuses on diffuse indirect lighting via SH interpolation, making it more performant but less precise [S5].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene geometry (for GV), Direct Light properties (direction, color), Camera position, Grid Resolution ($N$), Propagation Steps ($K$) [S2, unofficial].
*   **Output:** 3D textures `LPV_r`, `LPV_g`, `LPV_b` containing SH coefficients for indirect radiance; `LPV_gv` containing Gather Visibility (GV) masks [S2, unofficial].

**Data Structures:**
The method uses several 3D textures and buffers, all indexed by integer coordinates $(x, y, z)$ where $0 \le x, y, z < N$ [S2, unofficial].
1.  **LPV State Textures:** `RWTexture3D<float4> LPV_r`, `LPV_g`, `LPV_b`. Each cell stores 4 floats per channel (2nd order SH coefficients) [S2, unofficial].
2.  **Accumulation Buffer:** `RWTexture3D<float4> LPV_accum`. Stores direct light contributions scaled by `SH_GLOBAL_FACTOR` before being added to the main LPV buffers [S2, unofficial].
3.  **Previous State Textures:** `Texture3D<float4> LPV_r_prev`, `LPV_g_prev`, `LPV_b_prev`. Used as source data for neighbor lookups during propagation [S2, unofficial].
4.  **Gather Visibility (GV) Texture:** `RWTexture3D<float4> LPV_gv`. Stores packed SH coefficients representing visibility occlusion [S2, unofficial].
5.  **Shadow Textures:** `Texture2D<float4> ShadowTexture` (XYZ: normal, W: depth in $[-0.5, 0.5]$) and `Texture2D<float4> ShadowTextureColor` (RGB: surface color) [S2, unofficial].
6.  **Geometry Volume (GV) Buffer:** A 1D `ComputeBuffer` of size $4 \times N^3$ (integers), used to accumulate geometry data before packing into `LPV_gv` [S2, unofficial].

**Parameters:**
*   `GridResolution` ($N$): Dimension of the cubic LPV grid.
*   `propagateSteps` ($K$): Number of propagation iterations.
*   `SH_GLOBAL_FACTOR`: Constant scalar for damping direct light accumulation. Value: $0.3$ [S2, unofficial].
*   `gridPixelSize`: Physical size of each voxel.
*   `PropagationStep`: Integer flag for current step count (used to enable GV masks after step 0) [S2, unofficial].

**Steps:**

1.  **Geometry Volume (GV) Construction:**
    Render the scene from three orthogonal orientations (X, Y, Z axes) using a shadow camera [S2, unofficial]. For each pixel, calculate the surface normal in light-local space [S2, unofficial]. Convert the normal to a 2nd order SH cosine lobe representation, scaled by the squared cosine of the angle to the light ($\cos^2 \theta$) [S2, unofficial]. Accumulate these integer SH coefficients into the 1D GV buffer using atomic adds [S2, unofficial]. Pack the buffer into the 3D `LPV_gv` texture [S2, unofficial].

2.  **Initialization:**
    *   **ClearKernel:** Initialize `LPV_r`, `LPV_g`, `LPV_b`, and `LPV_accum` to zero. Dispatch with thread groups $(N+3)/4$.
    *   **BorderKernel:** Initialize the boundary faces of the LPV volume with global ambient SH coefficients (derived from sky color and directional light direction). Dispatch with thread groups $(N+7)/8$ using $8 \times 8 \times 1$ threads [S2, unofficial].

3.  **Injection (RSM to LPV):**
    Render the scene into 2D Reflective Shadow Maps (RSM) from the light's perspective. The RSM stores surface normals and depth [S3].
    *   For each pixel in the RSM, if depth is valid ($|depth| \le 0.5$):
        *   Calculate light factor: $light = -\mathbf{n}_{light} \cdot \mathbf{z}$, where $\mathbf{n}_{light}$ is the normal transformed to light-local space and $\mathbf{z}$ is the light direction (assumed +Z) [S2, unofficial]. If $light \le 0$, skip.
        *   Calculate depth index: $i_{depth} = \lfloor (depth + 0.5) \times N \rfloor$ [S2, unofficial].
        *   Convert the normal to a cosine lobe SH: $\mathbf{sh}_{normal} = \text{dirToCosineLobe}(\mathbf{n}_{light})$ [S2, unofficial].
        *   Inject into LPV: $\text{LPV}_{c}[x, y, i_{depth}] += \mathbf{sh}_{normal} \times \text{color}_c$, for $c \in \{r, g, b\}$ [S2, unofficial].

4.  **Propagation:**
    Repeat $K$ times:
    *   Swap `LPV_prev` textures with current `LPV` textures [S2, unofficial].
    *   **PropagateStepKernel:** For each voxel $(x, y, z)$:
        *   Initialize accumulators `cell` and `cell_gv` to zero [S2, unofficial].
        *   For each of the 6 neighbors (directions $\pm \hat{x}, \pm \hat{y}, \pm \hat{z}$):
            *   Retrieve neighbor SH coefficients from `LPV_prev` [S2, unofficial].
            *   Retrieve GV mask from `LPV_gv` (if `PropagationStep` $\ge 1$, else mask is zero) [S2, unofficial].
            *   Calculate **Side Face Contribution**:
                *   Solid angle constant: $0.12732$.
                *   Evaluation direction: $\mathbf{sh}_{eval} = \text{SIDE\_bigComponent} \times \mathbf{delta} + \text{SIDE\_smallComponent} \times \mathbf{face\_direction}$, where $\text{SIDE\_bigComponent} = 2/\sqrt{5} \approx 0.894427$ and $\text{SIDE\_smallComponent} = 1/\sqrt{5} \approx 0.4472135$ [S2, unofficial].
                *   $\mathbf{sh}_{face} = 0.12732 \times \max(0, \text{dot}(\mathbf{sh}_{neighbor}, \mathbf{sh}_{eval})) \times \text{dirToCosineLobe}(\mathbf{face\_direction})$ [S2, unofficial].
            *   Calculate **Direct Face Contribution**:
                *   Solid angle constant: $0.13477$.
                *   $\mathbf{sh}_{delta} = \text{dirToSH}(\mathbf{delta})$ [S2, unofficial].
                *   $\mathbf{sh}_{direct} = 0.13477 \times \max(0, \text{dot}(\mathbf{sh}_{neighbor}, \mathbf{sh}_{delta})) \times \text{dirToCosineLobe}(\mathbf{delta})$ [S2, unofficial].
            *   Update accumulators:
                *   $\text{cell}.\mathbf{sh} += \mathbf{sh}_{face} + \mathbf{sh}_{direct}$.
                *   Calculate visibility factor: $\text{factor} = 1.0 - \text{clamp}(\mathbf{sh}_{gvmask}.x \times \mathbf{sh}_{eval\_dir}.x + \text{abs}(\text{dot}(\mathbf{sh}_{gvmask}.yzw, \mathbf{sh}_{eval\_dir}.yzw)), 0, 1)$ [S2, unofficial].
                *   $\text{cell\_gv}.\mathbf{sh} += (\mathbf{sh}_{face} + \mathbf{sh}_{direct}) \times \text{factor}$.
        *   Write results: $\text{LPV}_c[x,y,z] = \text{cell\_gv}.\mathbf{sh}_c$.
        *   Add direct contribution to accumulation: $\text{LPV\_accum}[x,y,z] += \text{cell}.\mathbf{sh}_x \times \text{SH\_GLOBAL\_FACTOR}$ [S2, unofficial].
    *   **ClearBorderKernel:** Clear accumulation buffer on boundary faces. Dampen inner layer (depth 1 and $N-2$) by multiplying by $0.65$. Use memory barriers between clearing outer border and damping inner layer [S2, unofficial].

5.  **Final Gathering:**
    During deferred shading, sample `LPV_r`, `LPV_g`, `LPV_b` at the surface position to apply indirect diffuse lighting to dynamic objects [S5].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
SH_GLOBAL_FACTOR = 0.3
SIDE_BIG_COMPONENT = 0.894427  # 2/sqrt(5)
SIDE_SMALL_COMPONENT = 0.4472135  # 1/sqrt(5)
SIDE_FACE_SOLID_ANGLE = 0.12732
DIRECT_FACE_SOLID_ANGLE = 0.13477

def dir_to_cosine_lobe(normal):
    """Convert a direction vector to 2nd order SH cosine lobe coefficients [G]."""
    x, y, z = normal
    return [0.282095, -0.488603 * y, 0.488603 * z, -0.488603 * x]

def dir_to_sh(direction):
    """Convert a direction vector to 2nd order SH coefficients [G]."""
    return dir_to_cosine_lobe(direction)

def get_gv_mask(lpv_gv, id, delta):
    """Retrieve and average GV mask from 8 surrounding cells [S2, unofficial]."""
    delta_half = [d * 0.5 for d in delta]
    pos = [id[i] - delta_half[i] for i in range(3)]
    mask = [0.0, 0.0, 0.0, 0.0]
    for dx in (-1, 1):
        for dy in (-1, 1):
            for dz in (-1, 1):
                sample_pos = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
                for c in range(4):
                    mask[c] += lpv_gv[sample_pos][c]
    return [m / 8.0 for m in mask]

def get_gv_factor(sh_gvmask, sh_eval_direction):
    """Calculate visibility factor based on GV mask [S2, unofficial]."""
    dot_val = sh_gvmask[0] * sh_eval_direction[0] + abs(sh_gvmask[1] * sh_eval_direction[1] + sh_gvmask[2] * sh_eval_direction[2] + sh_gvmask[3] * sh_eval_direction[3])
    return 1.0 - max(0.0, min(1.0, dot_val))

def propagate_step(lpv_r_prev, lpv_g_prev, lpv_b_prev, lpv_gv, lpv_accum, grid_resolution, propagation_step):
    for z in range(grid_resolution):
        for y in range(grid_resolution):
            for x in range(grid_resolution):
                id = (x, y, z)
                # Each LPV channel stores a float4 (SH coefficients)
                cell_r = [0.0, 0.0, 0.0, 0.0]
                cell_g = [0.0, 0.0, 0.0, 0.0]
                cell_b = [0.0, 0.0, 0.0, 0.0]
                cell_gv_r = [0.0, 0.0, 0.0, 0.0]
                cell_gv_g = [0.0, 0.0, 0.0, 0.0]
                cell_gv_b = [0.0, 0.0, 0.0, 0.0]
                
                neighbors = [
                    (1, 0, 0), (-1, 0, 0),
                    (0, 1, 0), (0, -1, 0),
                    (0, 0, 1), (0, 0, -1)
                ]
                
                for dx, dy, dz in neighbors:
                    delta = (dx, dy, dz)
                    neighbor_id = (x + dx, y + dy, z + dz)
                    
                    # Get neighbor SH coefficients (float4 per channel)
                    n_sh_r = lpv_r_prev[neighbor_id]
                    n_sh_g = lpv_g_prev[neighbor_id]
                    n_sh_b = lpv_b_prev[neighbor_id]
                    
                    # Get GV Mask
                    if propagation_step < 1:
                        sh_gvmask = [0.0, 0.0, 0.0, 0.0]
                    else:
                        sh_gvmask = get_gv_mask(lpv_gv, id, delta)
                    
                    # Side Face Contribution
                    # face_direction is a permutation of delta for the side faces
                    face_direction = (delta[1], delta[2], delta[0])
                    sh_eval_dir = [
                        SIDE_BIG_COMPONENT * delta[i] + SIDE_SMALL_COMPONENT * face_direction[i]
                        for i in range(3)
                    ]
                    
                    sh_face_r = [SIDE_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_r, sh_eval_dir)) * c for c in dir_to_cosine_lobe(face_direction)]
                    sh_face_g = [SIDE_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_g, sh_eval_dir)) * c for c in dir_to_cosine_lobe(face_direction)]
                    sh_face_b = [SIDE_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_b, sh_eval_dir)) * c for c in dir_to_cosine_lobe(face_direction)]
                    
                    # Direct Face Contribution
                    sh_delta = dir_to_sh(delta)
                    sh_cur_cos_lobe = dir_to_cosine_lobe(delta)
                    
                    sh_direct_r = [DIRECT_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_r, sh_delta)) * c for c in sh_cur_cos_lobe]
                    sh_direct_g = [DIRECT_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_g, sh_delta)) * c for c in sh_cur_cos_lobe]
                    sh_direct_b = [DIRECT_FACE_SOLID_ANGLE * max(0.0, dot(n_sh_b, sh_delta)) * c for c in sh_cur_cos_lobe]
                    
                    # Accumulate
                    cell_r = [cell_r[i] + sh_face_r[i] + sh_direct_r[i] for i in range(4)]
                    cell_g = [cell_g[i] + sh_face_g[i] + sh_direct_g[i] for i in range(4)]
                    cell_b = [cell_b[i] + sh_face_b[i] + sh_direct_b[i] for i in range(4)]
                    
                    # GV Accumulate
                    factor = get_gv_factor(sh_gvmask, sh_eval_dir)
                    cell_gv_r = [cell_gv_r[i] + (sh_face_r[i] + sh_direct_r[i]) * factor for i in range(4)]
                    cell_gv_g = [cell_gv_g[i] + (sh_face_g[i] + sh_direct_g[i]) * factor for i in range(4)]
                    cell_gv_b = [cell_gv_b[i] + (sh_face_b[i] + sh_direct_b[i]) * factor for i in range(4)]
                
                # Write to LPV
                lpv_r[id] = cell_gv_r
                lpv_g[id] = cell_gv_g
                lpv_b[id] = cell_gv_b
                
                # Add direct contribution to accumulation
                lpv_accum[id] = [cell_r[0] * SH_GLOBAL_FACTOR, cell_g[0] * SH_GLOBAL_FACTOR, cell_b[0] * SH_GLOBAL_FACTOR, 0.0]

def inject_light(lpv_r, lpv_g, lpv_b, shadow_texture, shadow_texture_color, world_to_light_local_matrix, grid_resolution):
    for y in range(grid_resolution):
        for x in range(grid_resolution):
            normal_depth = shadow_texture[x, y]
            depth = normal_depth[3]
            if abs(depth) > 0.5:
                continue
            
            color = shadow_texture_color[x, y][:3]
            normal = normal_depth[:3]
            # Matrix-vector multiplication
            normal = normalize([
                world_to_light_local_matrix[0][0]*normal[0] + world_to_light_local_matrix[1][0]*normal[1] + world_to_light_local_matrix[2][0]*normal[2],
                world_to_light_local_matrix[0][1]*normal[0] + world_to_light_local_matrix[1][1]*normal[1] + world_to_light_local_matrix[2][1]*normal[2],
                world_to_light_local_matrix[0][2]*normal[0] + world_to_light_local_matrix[1][2]*normal[1] + world_to_light_local_matrix[2][2]*normal[2]
            ])
            light_factor = -normal[2]
            
            if light_factor <= 0:
                continue
                
            color = [c * light_factor for c in color]
            depth_normalized = depth + 0.5
            idepth = int(depth_normalized * grid_resolution)
            
            sh_normal = dir_to_cosine_lobe(normal)
            
            lpv_r[x, y, idepth] = [lpv_r[x, y, idepth][i] + sh_normal[i] * color[i] for i in range(4)]
            lpv_g[x, y, idepth] = [lpv_g[x, y, idepth][i] + sh_normal[i] * color[i] for i in range(4)]
            lpv_b[x, y, idepth] = [lpv_b[x, y, idepth][i] + sh_normal[i] * color[i] for i in range(4)]
```

## Subtopics

### [Octree Light Propagation Volumes](12437-octree-light-propagation-volumes.md)
Replaces the uniform 3D grid with a full octree, allowing higher fidelity near geometry and coarser approximation in empty space, reducing propagation iterations compared to uniform LPV.

### [Anisotropic Filtering of Volume Data for LPV](19778-anisotropic-filtering-of-volume-data-for-lpv.md)
A post-processing technique that uses a central difference scheme on SH coefficients to detect and dampen radiance flowing away from the surface normal, reducing light bleeding through walls.

## Operating characteristics
*   **Time Complexity:** $O(K \cdot N^3)$ per frame, where $K$ is the number of propagation steps and $N$ is the grid resolution. Each step involves a constant number of neighbor lookups and SH operations per voxel.
*   **Memory Complexity:** $O(N^3)$. Each voxel stores multiple 4-component floats (R, G, B, Accum, GV). Doubling the resolution increases memory usage by 8x [S3].
*   **Performance:** Efficient for dynamic scenes with large flat polygons and high-poly local details, suitable for VR [S2, unofficial]. However, it is less precise than Voxel Cone Tracing for specular effects [S5].
*   **Strengths:** Real-time performance, supports dynamic lights and geometry, provides color bleeding.
*   **Limitations:** Light leaking through thin geometry due to low resolution [S5]. Detail is constant in world space, which is suboptimal for distant objects [S3]. Does not affect translucency or decals [S3].
*   **When to use:** Dynamic global illumination for diffuse lighting in real-time engines (e.g., Unreal Engine 4.27, Unity) [S3][S5].
*   **When not to use:** Scenes requiring high-fidelity specular reflections or soft shadows (use Voxel Cone Tracing), or scenes with very fine geometry requiring high-resolution grids (memory prohibitive).

## Background
Light Propagation Volumes were introduced by Christophe Kaplanyan [S1, unofficial]. The technique was developed to provide real-time first-bounce indirect illumination for dynamic scenes. It was used in Unreal Engine 4.27 as a deprecated feature for dynamic global illumination [S3]. Kaplanyan et al. later developed a cascade variant (Cascaded LPV) to handle a wider range of scales [S1, unofficial]. The original I3D paper contains errors regarding the solid angles of side faces, which implementations must correct [S4, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] arigo/LPVTest, https://github.com/arigo/LPVTest, fetched 2026-10-27 (unofficial)
[S3] Light Propagation Volumes | Unreal Engine 4.27 ..., https://dev.epicgames.com/documentation/unreal-engine/light-propagation-volumes?application_version=4.27, fetched 2026-10-29
[S4] Light Propagation Volumes, https://blog.blackhc.net/projects/university/light-propagation-volumes/, fetched 2026-10-29 (unofficial)
[S5] Light Propagation Volumes: Technical Guide | wordAZ, https://www.wordaz.com/light-propagation-volumes, fetched 2026-10-29
