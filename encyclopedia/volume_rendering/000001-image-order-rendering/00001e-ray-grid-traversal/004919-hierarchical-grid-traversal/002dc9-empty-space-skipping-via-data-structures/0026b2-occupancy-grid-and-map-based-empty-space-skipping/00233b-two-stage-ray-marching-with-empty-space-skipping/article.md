# Two-stage Ray Marching with Empty-Space Skipping

Also called: Empty Space Compactness, Occupancy Map Empty Space Skipping, Occupancy-based early exit, Simple occupancy map traversal, Two-phase volumetric rendering

## Overview
Two-stage Ray Marching with Empty-Space Skipping is a rendering optimization that accelerates ray traversal in sparse volumetric data by bypassing empty regions using a precomputed occupancy map [S2, S3, unofficial]. It splits ray traversal into two phases: Stage 1 performs cheap occupancy lookups to find the entry point into a volume, and Stage 2 performs expensive density sampling only after entry [S2, unofficial]. This avoids evaluating complex density functions in empty space [S2, unofficial]. Unlike hierarchical structures like octrees, this method typically relies on a flat or sparse occupancy grid, offering a trade-off between memory overhead and traversal simplicity [S2, unofficial]. It builds on [Occupancy Grid and Map-Based Empty Space Skipping](3852-occupancy-grid-and-map-based-empty-space-skipping.md) [S1].

## How it works
The method operates in two distinct stages: an acceleration phase (Stage 1) to locate active regions, and a sampling phase (Stage 2) to compute the final color [S2, unofficial].

### Inputs and Outputs
*   **Inputs:** Volume data (3D grid of scalar density or color values) [S2, unofficial], an occupancy map (lower-resolution 3D grid indicating occupied/empty blocks) [S1], camera parameters (origin, direction, projection and world matrices) [S2, unofficial], and parameters including block size $B$, ray step size, maximum ray length, and density transfer function parameters [S1][S2, unofficial].
*   **Outputs:** Final image (2D texture with accumulated color and opacity per pixel) [S2, unofficial].

### Data Structures
1.  **Volume Grid:** A 3D array of voxel values [S2, unofficial]. Voxel indexing is flattened to 1D using row-major order:
    $$ \text{index} = z \cdot (X \cdot Y) + y \cdot X + x $$
    where $X, Y, Z$ are the dimensions of the volume grid [S2, unofficial].
2.  **Occupancy Map:** A 3D array of binary or categorical values [S1]. Each voxel corresponds to a block of $B \times B \times B$ voxels in the volume grid [S1]. A value of `0` indicates an empty block; `1` indicates an occupied block [S1][S2, unofficial].
3.  **Ray State:** `origin` (camera position), `direction` (normalized ray direction), `ray_length` (distance traveled), and `accumulatedDensity` (accumulated opacity) [S2, unofficial].

### Numbered Steps

#### Stage 1: Occupancy Lookup and Skip
1.  **Initialize Ray:** Set `ray_length = 0`, `stepSize` (distance per sample in world units), and `smokeValue = -1` (indicating not yet found) [S2, unofficial].
2.  **Loop for Entry:** While `smokeValue <= 0` AND `ray_length < _RayMaxLength`:
    a. Increment `ray_length` by `stepSize` [S2, unofficial].
    b. Calculate world position: $\mathbf{p}_{\text{world}} = \mathbf{origin} + \text{ray\_length} \cdot \mathbf{direction}$ [S2, unofficial].
    c. Convert $\mathbf{p}_{\text{world}}$ to occupancy map coordinates $\mathbf{u}_{\text{occ}}$ [S2, unofficial]. Map world position to volume voxel coordinates by adding `_BoundsExtent` offset, dividing by `_VoxelResolution`, and flooring [S2, unofficial]. Then divide by block size $B$ and floor:
        $$ \mathbf{u}_{\text{occ}} = \left\lfloor \frac{\lfloor (\mathbf{p}_{\text{world}} + \mathbf{offset}) / \text{voxelSize} \rfloor}{B} \right\rfloor $$
        [S2, unofficial].
    d. Query the occupancy map at $\mathbf{u}_{\text{occ}}$ [S2, unofficial]. If out of bounds, return `-1` [S2, unofficial].
    e. If the occupancy map value is `0` (empty), continue the loop [S1].
    f. If the occupancy map value is `1` (occupied), set `smokeValue = 1` and break the loop [S2, unofficial].
3.  **Exit Condition:** If `smokeValue` remains `<= 0` after exceeding `_RayMaxLength`, the ray misses the volume entirely. Output black color [S2, unofficial].

#### Stage 2: Density Sampling
1.  **Initialize Stage 2:** If `smokeValue == 1`, initialize `stage2StepNum = 0`, `accumulatedDensity = 0`, and `stage2StepMax = 40` [S2, unofficial].
2.  **Loop for Sampling:** While `stage2StepNum < stage2StepMax`:
    a. Calculate sample point: $\mathbf{p}_{\text{sample}} = \mathbf{origin} + \text{ray\_length} \cdot \mathbf{direction}$ [S2, unofficial].
    b. Sample density: Compute density $d$ at $\mathbf{p}_{\text{sample}}$ [S2, unofficial]. For example, using a smoothstep function based on distance from a center:
        $$ d = 1 - \text{smoothstep}(\text{smoothing}, 1.0, \text{normalizedDistance} + \text{noiseValue}) $$
        where $\text{normalizedDistance} = \|\mathbf{p}_{\text{sample}} - \mathbf{origin}_{\text{vol}}\| / \text{radius}$ [S2, unofficial].
    c. Accumulate density: Update `accumulatedDensity` scaled by `_DensityMult` [S2, unofficial].
    d. Increment `ray_length` by `stepSize` [S2, unofficial].
    e. Increment `stage2StepNum` [S2, unofficial].
3.  **Compositing:** Use standard volume rendering compositing (e.g., front-to-back) to compute the final color from `accumulatedDensity` and sample colors [S2, unofficial].

### Formulas
*   **Ray Direction Reconstruction:**
    $$ \mathbf{rayVector} = \text{normalize}\left( \mathbf{M}_{\text{camToWorld}} \cdot \mathbf{M}_{\text{invProj}} \cdot \begin{bmatrix} 2u - 1 \\ 2v - 1 \\ 0 \\ 1 \end{bmatrix} \right)_{xyz} $$
    where $u, v$ are normalized screen coordinates [S2, unofficial].
*   **Step Calculation in Occupancy Space:** The number of steps to the first sampling point outside the current region on dimension $j$ is $\Delta i_j = \lceil (1 + \lfloor \mathbf{u}_j \rfloor - \mathbf{u}_j) / \Delta \mathbf{u}_j \rceil$ if $\Delta \mathbf{u}_j > 0$, otherwise $\lceil (\lfloor \mathbf{u}_j \rfloor - \mathbf{u}_j) / \Delta \mathbf{u}_j \rceil$ [S1]. Vectorized: $\Delta \mathbf{i} = \lceil (\text{step}(\Delta \mathbf{u}) + \lfloor \mathbf{u} \rfloor - \mathbf{u}) / \Delta \mathbf{u} \rceil$ [S1]. The final step count is clamped to a minimum of 1: $\Delta i = \max(\min(\Delta \mathbf{i}), 1)$ [S1].
*   **Occupancy Map Step Distance:** $\Delta \mathbf{u}_{\text{occ}} = \frac{d_{\text{vol}}}{B} \Delta \mathbf{t}_{\text{vol}}$ [S1].
*   **Backward Step Adjustment:** After finding an occupied region, decrement the ray step number by $\Delta i_{\text{backward}} = -\lfloor f \rfloor$ to ensure the ray goes back at least one voxel length, accounting for interpolation or boundary isosurfaces [S1].

### Parameters
*   **B (Block Size):** The ratio of volume resolution to occupancy map resolution. Larger $B$ skips more empty voxels per sample but reduces precision near occupied regions [S1].
*   **stepSize:** Distance between samples. Affects performance and visual quality [S2, unofficial].
*   **_RayMaxLength:** Maximum distance a ray can travel before being terminated [S2, unofficial].
*   **_DensityMult:** Scaling factor for density accumulation [S2, unofficial].
*   **_Smoothing:** Parameter for the smoothstep function in density calculation [S2, unofficial].

### Edge Cases and Pitfalls
*   **Precision and Boundaries:** An occupancy map voxel indicating an empty block might still contain data near its boundaries due to interpolation or isosurfaces [S1]. The backward step adjustment ensures the ray samples at least one voxel into the occupied region [S1].
*   **Fixed Step Limits:** Stage 2 ignores volume bounds if it runs for a fixed number of steps regardless of whether the ray has exited the voxel grid, causing smoke to bleed past the volume boundary [S2, unofficial].
*   **Asymmetric Bounds Checks:** Incorrect bounds checking logic (e.g., checking `position.y < -_BoundsExtent.y + _BoundsExtent.y`) can anchor the volume incorrectly or cause misinterpretation of bounds [S2, unofficial].
*   **Variable Shadowing:** Using variable names like `length` that shadow intrinsic functions (e.g., HLSL `length()`) can cause compilation errors or incorrect behavior [S2, unofficial].
*   **Screen-Space vs World-Space Noise:** Sampling noise using screen UVs pins the noise pattern to the screen, causing it to "swim" as the camera moves [S2, unofficial]. Correct implementation requires sampling noise using world position to attach detail to the volume [S2, unofficial].
*   **Resuming Skipping:** Empty space skipping resumes only when the occupancy map coordinate $u_{occ}$ changes and the previously sampled voxel had zero opacity [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_ray_marching(ray_origin, ray_direction, volume_grid, occupancy_map, params):
    """
    ray_origin: float3
    ray_direction: float3
    volume_grid: 3D array of floats
    occupancy_map: 3D array of ints (0 or 1)
    params: dict containing B, stepSize, rayMaxLength, densityMult, smoothing, etc.
    """
    ray_length = 0.0
    smoke_value = -1.0
    step_size = params['stepSize']
    ray_max_length = params['rayMaxLength']
    voxel_size = params['voxelSize']
    bounds_extent = params['boundsExtent']
    volume_dims = params['volumeDims']
    occ_dims = params['occDims']
    B = params['B']
    
    # Stage 1: Occupancy Lookup and Skip
    while smoke_value <= 0 and ray_length < ray_max_length:
        ray_length += step_size
        pos_world = ray_origin + ray_length * ray_direction
        
        # Convert world pos to occupancy map coords
        # Add offset, divide by voxel size, floor to get volume voxel coords
        u_vol = floor((pos_world + bounds_extent) / voxel_size)
        
        # Check volume bounds
        if not (0 <= u_vol.x < volume_dims.x and 0 <= u_vol.y < volume_dims.y and 0 <= u_vol.z < volume_dims.z):
            smoke_value = -1
        else:
            # Divide by block size B and floor to get occupancy map coords
            u_occ = floor(u_vol / B)
            # Check occupancy map bounds
            if not (0 <= u_occ.x < occ_dims.x and 0 <= u_occ.y < occ_dims.y and 0 <= u_occ.z < occ_dims.z):
                smoke_value = -1
            else:
                smoke_value = occupancy_map[u_occ.x, u_occ.y, u_occ.z]
                
    if smoke_value <= 0:
        return vec3(0.0, 0.0, 0.0)
        
    # Apply backward step adjustment to account for interpolation boundaries [S1]
    sampling_factor = 1.0  # f from Eq. (2) in source
    ray_length -= step_size * floor(sampling_factor)
        
    # Stage 2: Density Sampling
    stage2_step_num = 0
    accumulated_density = 0.0
    color = vec3(0.0)
    stage2_step_max = 40
    density_mult = params['densityMult']
    smoothing = params['smoothing']
    smoke_origin = params['smokeOrigin']
    smoke_radius = params['smokeRadius']
    noise_texture = params['noiseTexture']
    
    while stage2_step_num < stage2_step_max:
        sample_point = ray_origin + ray_length * ray_direction
        
        # Sample density
        dist_from_origin = norm(sample_point - smoke_origin)
        normalized_dist = dist_from_origin / smoke_radius
        # World-space noise sampling
        noise_val = noise_texture[uint2(floor(sample_point.x * 10.0), floor(sample_point.y * 10.0))] 
        density = 1.0 - smoothstep(smoothing, 1.0, normalized_dist + noise_val)
        
        # Accumulate density
        accumulated_density += density * density_mult
        
        # Compositing (front-to-back)
        alpha = 1.0 - exp(-accumulated_density)
        # Sample volume color (simplified as density for this example)
        sample_color = vec3(density, density, density)
        color = color * (1.0 - alpha) + sample_color * alpha
        
        ray_length += step_size
        stage2_step_num += 1
        
    return color
```

## Subtopics

### [PDF Light Weight Space Leaping](5848-pdf-light-weight-space-leaping.md)
PDF Light Weight Space Leaping (LWSL) is a space-leaping acceleration technique for volume rendering that exploits ray coherence to skip empty space without requiring pre-processing or 3D data structures. It divides image-plane rays into two groups: detector rays, which perform full ray casting to determine the distance to the first non-empty cell, and space leap rays, which are accelerated by skipping empty space based on information propagated from detector rays. Unlike data-structure-based methods (e.g., DFB) or temporal coherence techniques, LWSL is an image-space method with memory and run-time complexity proportional only to the image size, making it independent of dataset complexity and transfer function changes.

### [Volume Occupancy Map Skip](5991-volume-occupancy-map-skip.md)
Volume Occupancy Map Skip is a rendering optimization that accelerates ray traversal in sparse volumetric data by bypassing empty regions. It builds on [Two-stage Ray Marching with Empty-Space Skipping](2985-two-stage-ray-marching-with-empty-space-skipping.md) by using a preprocessed occupancy map to jump directly from one non-empty voxel to the next, avoiding density evaluations in empty space. Unlike [PDF Light Weight Space Leaping](5848-pdf-light-weight-space-leaping.md), which typically uses hierarchical structures like octrees for space leaping, this method relies on a flat or sparse occupancy grid to identify empty voxels, offering a trade-off between memory overhead and traversal simplicity for specific sparse datasets.

### [Space Leaping with Occupancy Map](23149-space-leaping-with-occupancy-map.md)
Space Leaping with Occupancy Map is a hardware-efficient acceleration technique for volume ray casting that skips empty or non-contributing sub-cubes using a compact occupancy map stored in on-chip SRAM. Unlike distance volume approaches which require significant memory and latency, this method uses a single bit per sub-cube (or an 8-bit hierarchical entry) to determine if sampling is necessary, allowing for classification-dependent skipping where voxels are marked based on transfer function criteria rather than just zero-value emptiness. It sets itself apart from sibling methods by prioritizing low-latency SRAM lookup and minimal logic overhead (less than 1% of FPGA logic) over the complexity of full distance fields, enabling high clock frequencies (>100 MHz).

## Operating characteristics
*   **Time Complexity:** Stage 1 is $O(k)$ where $k$ is the number of empty blocks skipped [G]. Stage 2 is $O(m)$ where $m$ is the number of samples in the occupied region [G]. Overall complexity is proportional to the number of occupied voxels traversed [S3, unofficial].
*   **Memory Complexity:** Requires storage for the volume grid and the occupancy map [G]. The occupancy map size is $(N/B)^3$ where $N$ is the volume resolution and $B$ is the block size [S1].
*   **Measured Performance:** Performance gains depend on the sparsity of the volume. For highly sparse volumes, skipping empty space can lead to substantial speedups [S3, unofficial].
*   **Strengths:** Simple to implement, effective for sparse volumes [S2, unofficial].
*   **Limitations:** Requires precomputation of the occupancy map, which can be costly for dynamic volumes. Precision near boundaries may require additional handling [S1]. Fixed step limits in Stage 2 can cause artifacts if not carefully tuned [S2, unofficial].
*   **When to Use:** Ideal for sparse volumetric data where large portions of the volume are empty [G]. Suitable for real-time rendering where precomputation is acceptable [S2, unofficial].
*   **When Not to Use:** Not suitable for dense volumes where most voxels are occupied, as the overhead of checking the occupancy map may outweigh the benefits [G]. Also less effective for dynamic volumes where the occupancy map needs frequent updates [S2, unofficial].

## Background
The concept of empty space skipping in volume rendering has been explored in various forms, including the use of distance maps and occupancy grids. The specific two-stage approach with a flat occupancy map is a practical implementation of these ideas, often used in real-time rendering contexts [S1][S2, unofficial]. The method is particularly relevant in fields like medical imaging and material science, where sparse volumetric data is common [S3, unofficial].

## Sources
[S1] Efficient ray casting of volumetric images using distance maps for empty space skipping, https://doi.org/10.1007/s41095-019-0155-y, fetched 2026-10-24
[S2] Schokolasbotter/volumetric-smoke-raymarching, https://github.com/Schokolasbotter/volumetric-smoke-raymarching, fetched 2026-10-28 (unofficial)
[S3] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
