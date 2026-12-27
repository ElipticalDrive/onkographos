# Dynamic Subsampling for Preview Rendering

Also called: Adaptive Preview Rendering, Adaptive sampling adjustment, Adaptive sub-sampling, Adaptive sub-sampling along the ray, Preview rendering, Subsample VDI, VDI Subsampling for Preview Rendering

## Overview
Dynamic Subsampling for Preview Rendering is a technique to maintain high frame rates during interactive remote visualization when the camera viewpoint deviates significantly from the VDI generation viewpoint, where rendering performance typically degrades due to the anisotropic shape of the Volumetric Depth Image (VDI) [S1]. It sets itself apart from its siblings by combining image-space downsampling with adaptive ray-space subsampling that distributes samples based on the local density of supersegments stored in an acceleration grid, rather than using uniform or view-adapted stepping distances alone [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** The VDI data structure (containing supersegment lists $\mathbb{L}$ and supersegments $\mathbb{S}$), an acceleration grid storing the count of supersegments per cell, the current camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, the image space downsampling factor $D_I$, and the ray space subsampling factor $D_R$ [S1].
*   **Outputs:** A rendered image at display resolution (e.g., $1920 \times 1080$) [S1].

**Data Structures:**
*   **Acceleration Grid:** A 3D grid where each cell stores the number of supersegments $\mathbb{S}$ intersecting that cell [S1].
*   **Supersegment List ($\mathbb{L}_i$):** A list of supersegments associated with a specific grid cell or NDC coordinate region [S1].
*   **Supersegment ($\mathbb{S}_j^i$):** A geometric primitive (typically a slab or segment) storing color and opacity information [S1].

**Parameters:**
*   $D_I$: Image space downsampling factor. $D_I=1.0$ is full resolution. Values $<1.0$ decrease the number of rays [S1].
*   $D_R$: Ray space subsampling factor. Used to thin samples uniformly along the ray. Typically manually chosen (e.g., $0.3$ during navigation, or $0.14$ for high performance) [S1].
*   Target Frame Rate: Used by the dynamic PI controller to adjust $D_I$ [S1].

**Algorithm Steps:**
1.  **Image Space Subsampling:** Determine the number of rays to cast based on $D_I$. If $D_I < 1.0$, cast rays at a lower resolution grid [S1].
2.  **Ray Marching Loop:** For each ray, iterate along the view direction. The ray traverses the acceleration grid cells [S1].
3.  **Sample Count Determination:** For each grid cell intersected by the ray, calculate the number of samples $N_{cell}$ to place within that cell:
    $$ N_{cell} = D_R \times L_{cell} \times C_{cell} $$
    Where:
    *   $L_{cell}$ is the intersection length of the ray with the cell [S1].
    *   $C_{cell}$ is the number of supersegments $\mathbb{S}$ stored in that cell (retrieved from the acceleration grid) [S1].
    *   $D_R$ is the ray space subsampling factor [S1].
4.  **Sample Placement:** Place $N_{cell}$ samples at regular intervals along the ray segment within the current cell [S1].
5.  **Supersegment Query:** For each sample point $\mathbf{p}$:
    a.  Convert $\mathbf{p}$ to NDC space to determine its $x$ and $y$ coordinates [S1].
    b.  Use the $x$ and $y$ coordinates to find the corresponding supersegment list $\mathbb{L}_i$ [S1].
    c.  Search $\mathbb{L}_i$ to find the specific supersegment $\mathbb{S}_j^i$ that contains $\mathbf{p}$ (if any) using the algorithm described in the parent article's Section 4.2 [S1].
    d.  If a supersegment is found, retrieve its color and opacity [S1].
    e.  If no supersegment is found, the sample contributes no color (transparent) [S1].
6.  **Opacity Correction:** Approximate length-based opacity correction using the distance from the previous sample instead of calculating exact intersection lengths with the supersegment boundaries [S1].
7.  **Compositing:** Composite the sampled colors and opacities along the ray using standard front-to-back or back-to-front compositing [S1].
8.  **Upsampling:** If $D_I < 1.0$, upsample the resulting lower-resolution image to the display resolution using bilinear interpolation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_preview_vdi(ray_origin, ray_direction, acceleration_grid, D_I, D_R, target_fps, current_fps):
    # 1. Dynamic Image Space Subsampling
    # Use a PI controller to adjust D_I based on frame rate error
    D_I = pi_controller_update(D_I, target_fps, current_fps)
    
    # Determine resolution based on D_I
    display_width, display_height = 1920, 1080
    render_width = int(display_width * D_I)
    render_height = int(display_height * D_I)
    
    # Initialize output buffer
    image = zeros((render_height, render_width, 3))
    
    # 2. Cast Rays
    for y in range(render_height):
        for x in range(render_width):
            # Map pixel to NDC or world ray
            ray_o, ray_d = pixel_to_ray(x, y, render_width, render_height, camera_matrix)
            
            # 3. Ray Marching with Adaptive Subsampling
            color = vec3(0.0)
            alpha = 0.0
            t = 0.0
            prev_t = 0.0
            
            # Traverse acceleration grid cells
            cells = get_intersected_cells(ray_o, ray_d, acceleration_grid)
            
            for cell in cells:
                # Get supersegment count for this cell
                C_cell = cell.supersegment_count
                
                # Calculate intersection length with cell
                t_enter, t_exit = cell.intersect(ray_o, ray_d)
                L_cell = t_exit - t_enter
                
                # Calculate number of samples for this cell
                N_cell = D_R * L_cell * C_cell
                
                # Ensure at least 1 sample if C_cell > 0, else 0
                if N_cell < 1.0 and C_cell > 0:
                    N_cell = 1.0
                elif C_cell == 0:
                    N_cell = 0
                
                # Place samples at regular intervals within the cell
                for k in range(int(N_cell)):
                    # Interpolate t within the cell segment
                    if N_cell > 1:
                        t_sample = t_enter + (k / (N_cell - 1)) * L_cell
                    else:
                        t_sample = t_enter + 0.5 * L_cell
                    
                    # Sample position in world space
                    p_world = ray_o + t_sample * ray_d
                    
                    # 4. Supersegment Query
                    # Convert to NDC to find list index (simplified)
                    ndc_coords = world_to_ndc(p_world)
                    list_index = get_ndc_list_index(ndc_coords.x, ndc_coords.y)
                    
                    supersegment = None
                    if list_index in acceleration_grid.supersegment_lists:
                        supersegment_list = acceleration_grid.supersegment_lists[list_index]
                        # Find supersegment containing p_world
                        # This uses the algorithm from Section 4.2 of the source
                        supersegment = find_supersegment_in_list(supersegment_list, p_world)
                    
                    if supersegment is not None:
                        # 5. Opacity Correction
                        # Approximate using distance from previous sample
                        dt = t_sample - prev_t
                        if dt < 0: dt = 0 # Guard against negative dt due to float error
                        
                        # Get color and opacity from supersegment
                        c_s = supersegment.color
                        a_s = supersegment.opacity
                        
                        # Apply opacity correction factor based on dt
                        # Note: Exact formula for correction depends on supersegment geometry,
                        # but source states it is approximated by distance from previous sample.
                        # Assuming standard volume rendering compositing with length correction:
                        # alpha_contrib = a_s * (dt / L_cell) # Simplified approximation
                        # Source says: "Approximate length-based opacity correction using the distance from the previous sample"
                        # We assume the supersegment's stored opacity is per-unit-length or needs scaling.
                        # Let's assume standard compositing:
                        
                        alpha_contrib = a_s * dt # Simplified model based on "distance from previous sample"
                        
                        # Front-to-back compositing
                        color = color + (1.0 - alpha) * c_s * alpha_contrib
                        alpha = alpha + (1.0 - alpha) * alpha_contrib
                        
                        prev_t = t_sample
                    
                    t = t_sample
            
            # Store result in image buffer
            image[y, x] = color / max(alpha, 1e-6) if alpha > 0 else vec3(0.0)
            
    # 6. Upsampling
    if D_I < 1.0:
        image = bilinear_interpolate_upsample(image, display_width, display_height)
        
    return image
```

**Edge Cases and Pitfalls:**
*   **Manual Tuning:** $D_R$ lacks automatic control and must be manually activated and tuned by the user, which can lead to suboptimal performance if not adjusted correctly [S1].
*   **Jerkiness:** Rapid navigation phases can cause jerkiness in frame rate stability despite the PI controller adjusting $D_I$ [S1].
*   **Precision:** The approximation of opacity correction using the distance from the previous sample may introduce artifacts if the step size is too large or if supersegment boundaries are not aligned with sample points [S1].
*   **Empty Cells:** The method naturally skips empty cells (where $C_{cell}=0$), but the logic must correctly handle transitions between empty and non-empty regions [S1].

## Subtopics

### VTK Frame Rate Targeting & Adaptive Sampling
Uses frame rate targeting to adjust sampling, but does not specifically use VDI supersegment density for adaptive ray subsampling. [Link](12375-vtk-frame-rate-targeting-adaptive-sampling.md)

### View Adapted Stepping Distances
Adjusts step size based on view direction and local geometry, but does not use the VDI acceleration grid for sample distribution. [Link](13215-view-adapted-stepping-distances.md)

### GPU-adaptive Volume Downsampling
Focuses on downsampling the volume data itself on the GPU, rather than subsampling the rendering of a pre-computed VDI. [Link](19919-gpu-adaptive-volume-downsampling.md)

## Operating characteristics
*   **Time Complexity:** The complexity depends on the number of rays ($N_{rays} \propto D_I^2$) and the number of samples per ray. The number of samples per ray is proportional to the sum of supersegment counts in intersected cells, scaled by $D_R$. Thus, complexity is roughly $O(N_{rays} \cdot \bar{N}_{samples})$, where $\bar{N}_{samples}$ is the average number of samples per ray [S1].
*   **Memory Complexity:** Dominated by the storage of the VDI, acceleration grid, and supersegment lists. The rendering itself requires minimal additional memory [S1].
*   **Measured Performance:** On the Richtmyer-Meshkov dataset with a $30^\circ$ viewpoint deviation:
    *   Full resolution ($D_I=1.0$) yields 45 fps with SSIM=1.0 [S1].
    *   Image subsampling alone ($D_I=0.2$) yields ~150 fps but SSIM drops to 0.88 [S1].
    *   Combined adaptive ray subsampling ($D_R=0.14$) and image subsampling ($D_I=0.6$) yields ~150 fps with SSIM=0.94 [S1].
    *   In an interactive session, the method maintained a steady 25 fps through most of the session, with jerkiness during rapid navigation [S1].
*   **Strengths:** Maintains high frame rates during large viewpoint deviations; combines well with image-space subsampling to achieve better quality than image subsampling alone for the same frame rate [S1].
*   **Limitations:** Requires manual tuning of $D_R$; jerkiness during rapid navigation; directional lighting effects (e.g., specular) cannot be realized with VDI [S1].
*   **When to Use:** When rendering large volumes remotely using VDIs and the camera viewpoint deviates significantly from the generation viewpoint [S1].
*   **When Not to Use:** When high-fidelity directional lighting is required; when manual tuning of parameters is not feasible [S1].

## Background
The method was proposed by Gupta and Sbalzarini in 2023 as part of an efficient raycasting method for Volumetric Depth Images (VDIs) used in remote visualization of large volumes [S1]. It addresses the problem of performance degradation when the camera viewpoint deviates from the VDI generation viewpoint, which is common in interactive remote visualization scenarios [S1]. The work is an extension of VDI generation techniques by Frey et al. and is implemented as an extension of the open-source visualization library scenery [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
