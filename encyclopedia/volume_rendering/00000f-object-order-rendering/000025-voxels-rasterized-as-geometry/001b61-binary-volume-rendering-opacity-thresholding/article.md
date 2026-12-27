# Binary Volume Rendering (Opacity Thresholding)

Also called: Binary voxel rendering, Opacity Thresholding, Procedural Texture Map Thresholding, Threshold (Surface) Rendering, Threshold projection

## Overview
Binary volume rendering converts scalar field data into a 3D binary array by applying a threshold, then renders the resulting occupied voxels as opaque geometric primitives or via direct projection [S1, S4, unofficial]. It solves the problem of visualizing specific structures within a volume by isolating them from background noise or less relevant tissues, effectively reducing the rendering task to projecting opaque surfaces [S2, S4, unofficial]. Unlike direct volume rendering which blends semi-transparent voxels, this method treats voxels as either fully opaque or fully transparent, making it distinct from its siblings in the "Voxels rasterized as geometry" family by eliminating alpha blending in favor of binary visibility and depth buffering [S1, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar density function $f(x)$ sampled on a cubic lattice of voxels, and a threshold value $K$ [S4, unofficial].
*   **Output:** A 2D image representing the surface corresponding to the threshold interface [S2, unofficial].

**Data Structures:**
*   **Binary Volume Array:** A 3D array where each element is 1 if $f(x) \ge K$ and 0 otherwise [S1, S4, unofficial].
*   **Surface Voxel List (Optional):** A list of voxels that have at least one neighbor with a value of 0, representing the boundary of the opaque volume [S3, S4, unofficial]. Interior voxels (surrounded by 1s) are guaranteed to be hidden and can be skipped [S3, S4, unofficial].

**Steps:**
1.  **Thresholding:** For each voxel at position $x$, compute the binary value $b(x)$:
    $$
    b(x) = \begin{cases} 
    1 & \text{if } f(x) \ge K \\
    0 & \text{otherwise}
    \end{cases}
    $$
    This creates a 3D binary array [S1, S4, unofficial]. Alternatively, a transfer function can be defined where the extinction coefficient $\tau = \infty$ if $f(x) > K$ and $\tau = 0$ otherwise [S3, unofficial].
2.  **Primitive Generation:**
    *   **Cuberille Method:** Treat each voxel with $b(x)=1$ as an opaque cube with six polygonal faces [S1, unofficial].
    *   **Surface Extraction:** Identify surface voxels (boundary of the opaque volume) to skip interior voxels [S3, S4, unofficial].
    *   **Texture Mapping Alternative:** Create a 2-entry texture map with entries for fully transparent ($\alpha=0$) and fully opaque ($\alpha=1$). Set texture coordinates based on local data value to index into the appropriate entry [S5, book].
3.  **Projection and Rasterization:**
    *   Project the opaque voxels or their front faces onto the image plane [S4, unofficial].
    *   Use a z-buffer (depth buffer) to determine visibility [S3, unofficial].
    *   Alternatively, use a back-to-front or front-to-back painter's algorithm to overwrite pixels [S1, S4, unofficial].
    *   For ordered traversal (e.g., Upson and Keeler), traverse data planes and rows in an order that ensures correct visibility (far to near) [S6, unofficial].
4.  **Shading (Optional):**
    *   **Simple:** Use z-buffer depth to shade distant pixels darker [S4, unofficial].
    *   **Normal Estimation:** Estimate surface normals to apply realistic lighting. Methods include estimating slope from z-buffer values at neighboring pixels, using cube face orientation and neighbor status in the boundary, or computing gradients of $f(x)$ via finite differences at neighboring voxels [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_volume_rendering(volume_data, threshold_K, camera_matrix, image_width, image_height, voxel_size=1.0):
    """
    Renders a binary volume using thresholding and z-buffering.
    
    Args:
        volume_data: 3D list of scalar values f(x).
        threshold_K: Scalar threshold value.
        camera_matrix: 4x4 MVP matrix.
        image_width, image_height: Dimensions of the output image.
        voxel_size: Physical size of each voxel.
        
    Returns:
        image: 2D list of rendered RGB colors.
        depth_buffer: 2D list of depth values.
    """
    # Initialize buffers
    depth_buffer = [[float('inf')] * image_width for _ in range(image_height)]
    image = [[[0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    
    # Step 1: Thresholding
    binary_mask = [[[1 if volume_data[x][y][z] >= threshold_K else 0 
                     for z in range(len(volume_data[0][0]))] 
                    for y in range(len(volume_data[0]))] 
                   for x in range(len(volume_data))]
    
    # Step 2 & 3: Projection and Rasterization
    for x in range(len(volume_data)):
        for y in range(len(volume_data[0])):
            for z in range(len(volume_data[0][0])):
                if binary_mask[x][y][z] == 0:
                    continue
                
                # Convert voxel index to world position [G]
                world_x = x * voxel_size
                world_y = y * voxel_size
                world_z = z * voxel_size
                
                # Project to clip space
                clip_pos = [
                    camera_matrix[0][0]*world_x + camera_matrix[0][1]*world_y + camera_matrix[0][2]*world_z + camera_matrix[0][3],
                    camera_matrix[1][0]*world_x + camera_matrix[1][1]*world_y + camera_matrix[1][2]*world_z + camera_matrix[1][3],
                    camera_matrix[2][0]*world_x + camera_matrix[2][1]*world_y + camera_matrix[2][2]*world_z + camera_matrix[2][3],
                    camera_matrix[3][0]*world_x + camera_matrix[3][1]*world_y + camera_matrix[3][2]*world_z + camera_matrix[3][3]
                ]
                
                if clip_pos[3] <= 0:
                    continue
                
                # Perspective division to NDC [G]
                ndc_x = clip_pos[0] / clip_pos[3]
                ndc_y = clip_pos[1] / clip_pos[3]
                
                # Check viewport bounds [G]
                if not (0.0 <= ndc_x <= 1.0 and 0.0 <= ndc_y <= 1.0):
                    continue
                
                # Map NDC to screen coordinates [G]
                screen_x = int((ndc_x * 0.5 + 0.5) * image_width)
                screen_y = int((1.0 - (ndc_y * 0.5 + 0.5)) * image_height)
                
                # Z-buffer test
                if clip_pos[3] < depth_buffer[screen_y][screen_x]:
                    depth_buffer[screen_y][screen_x] = clip_pos[3]
                    # Simple depth shading
                    intensity = 1.0 / (1.0 + clip_pos[3])
                    image[screen_y][screen_x] = [intensity, intensity, intensity]
                    
    return image, depth_buffer
```

**Parameters:**
*   **Threshold ($K$):** The scalar value separating opaque from transparent voxels. In medical imaging, this isolates bone or specific tissues [S3, S4, unofficial].
*   **Opacity Threshold (Variant):** In some modern variants (OBT), a small opacity threshold (e.g., 0.005) is used to select voxels [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Sugar Cube Appearance:** Voxels have no defined extent, leading to a blocky appearance. Resampling or interpolation is necessary to smooth the surface [S1, unofficial].
*   **Artifacts:** Binary classification can cause spurious surfaces (false positives) or holes (false negatives) [S1, unofficial].
*   **Interior Voxels:** Rendering all opaque voxels is inefficient. Identifying and skipping interior voxels is crucial for performance [S4, unofficial].
*   **Threshold Selection:** Choosing the wrong threshold can exclude thin geometry or include noise [S8, unofficial].

## Subtopics

### Upson and Keeler Algorithm
The first object-order algorithm for binary volumes, processing voxels in front-to-back order to accumulate pixel values iteratively [S6, unofficial]. It projects only voxels with a value of one, traversing data planes and rows in an order that ensures correct visibility (far to near) [S6, unofficial]. It supports axis-parallel clipping planes by limiting traversal bounds and generates a depth image by overwriting pixel values with voxel distance [S6, unofficial].

### Opacity-based Thresholding (OBT)
A voxel selection scheme that selects voxels based on a predefined opacity threshold (e.g., 0.005) [S7, unofficial]. Tested thresholds include {0, 0.0025, 0.005, 0.0075, 0.01, 0.02, 0.05, 0.1} [S7, unofficial]. Excessive generation of fine-grained primitives in non-object regions degrades rendering quality, especially with threshold 0 [S7, unofficial]. On the CO3D dataset, OBT yields PSNR 21.21, SSIM 0.859, LPIPS 0.223, and uses 22,867 voxels [S7, unofficial].

### 1-Bit Voxel Thresholding via Compositor Color Ramp
A technique that converts continuous emissive render output into binary voxel data matching 1-bit depth by thresholding pixel values in a compositor [S8, unofficial]. It involves setting object materials to emissive, using a color ramp node to define the cutoff threshold, and parsing the resulting images to extract binary voxel states [S8, unofficial]. The threshold is visually adjusted and must be carefully chosen to avoid missing thin geometry [S8, unofficial].

## Operating characteristics
*   **Performance:** Fast for simple structures due to the lack of blending calculations [S3, S4, unofficial]. Performance degrades if the threshold is too low, generating many small primitives [S7, unofficial].
*   **Strengths:** Simple implementation, fast rendering, effective for isolating high-density structures like bone [S3, S4, unofficial].
*   **Limitations:** Loses internal structure and gradient information, suffers from aliasing and "sugar cube" artifacts without interpolation, sensitive to threshold selection [S1, S8, unofficial].
*   **When to Use:** Medical visualization of bone or highly opaque tissues, binary mask visualization, real-time applications where speed is critical and detail is less important [S3, S4, unofficial].
*   **When Not to Use:** When internal volume details, gradients, or semi-transparent structures need to be visualized [S1, unofficial].

## Background
Binary volume rendering originated as a method to simplify volume visualization by reducing it to surface rendering [S2, unofficial]. The cuberille algorithm, which treats 1s as opaque cubes, was introduced by Herman [S1, unofficial]. The Upson and Keeler algorithm was the first object-order method reported in literature, processing voxels in front-to-back order [S6, unofficial]. Early medical visualizations used this technique to isolate bone by setting the extinction coefficient to infinity above a threshold [S3, unofficial]. The technique has evolved to include texture mapping approaches for procedural thresholding [S5, book] and modern variants like OBT for voxel selection [S7, unofficial].

## Sources
[S1] DTIC ADA214792: Interactive Visualization of 3D Medical Data. Revision, https://archive.org/details/DTIC_ADA214792, fetched 2026-10-26 (unofficial)
[S2] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S3] Optical Models for Direct Volume Rendering - DocsLib, https://docslib.org/doc/3914352/optical-models-for-direct-volume-rendering, fetched 2026-10-27 (unofficial)
[S4] Mathematical models for volume rendering and neutron transport, https://digital.library.unt.edu/ark:/67531/metadc1274949/?q=volume rendering equation, fetched 2026-10-28 (unofficial)
[S5] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S6] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S7] VS-Splat: Voxel-Selective feed-forward Gaussian Splatting for end-to-end 3D object reconstruction from sparse-views, https://doi.org/10.48550/arxiv.2609.12343, fetched 2026-10-26 (unofficial)
[S8] Tiny volumetric display, https://mitxela.com/projects/candle, fetched 2026-10-26 (unofficial)
