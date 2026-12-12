# Footprint Evaluation

Also called: Footprint Mapping, Splatting (Westover), Westover 1990, Westover Splatting, Westover's Footprint Evaluation, Westover's Splatting

## Overview
Footprint Evaluation is a forward-mapping, object-order volume rendering algorithm that projects each voxel of a 3D volume onto the 2D image plane as a weighted footprint, accumulating contributions to form the final image [S1, unofficial][S4, unofficial][S13, unofficial]. It solves the problem of reconstructing a continuous scalar field from discrete voxel samples by convolving the data with a spherically symmetric reconstruction kernel, effectively "throwing" kernels onto the drawing plane [S3, unofficial][S8, unofficial]. Unlike ray casting, which is an image-order method that integrates along rays, Footprint Evaluation builds the image voxel-by-voxel, distributing energy from input samples to output pixels [S11, unofficial][S13, unofficial]. It sets itself apart from its siblings by relying on pre-integrated 2D footprint tables to avoid on-the-fly 3D kernel integration, trading some compositing accuracy for significant speed advantages in object-order traversal [S4, unofficial][S5, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volume grid of voxels with scalar values $f(v_k)$, a viewing transformation matrix, and a reconstruction kernel $w$ (typically a 3D Gaussian).
*   **Output:** A 2D image where each pixel contains the accumulated color and opacity from all projected footprints.

**Data Structures**
1.  **Volume Grid:** An array of voxels.
2.  **Footprint Table:** A pre-computed 2D lookup table storing the discrete integration of the 3D kernel along the ray axis. For orthographic projections, one generic table suffices for all voxels. For perspective projections, a view-transformed table is required [S11, unofficial][S14, unofficial].
3.  **Sheet Buffer:** A temporary 2D buffer aligned with the image plane (or volume slices) used to accumulate splats before compositing into the final image [S2][S8, unofficial].
4.  **Compositing Buffer:** The final image buffer where sheet buffers are composited [S8, unofficial].

**Formulas**
The continuous volume function $f_r(v)$ is reconstructed by summing weighted kernels:
$$ f_r(v) = \sum_k w(v - v_k) f(v_k) $$
where $f(v_k)$ is the density at sample $k$ and $w$ is the spherically symmetric reconstruction kernel [S3, unofficial][S8, unofficial].

The intensity $I(p)$ for a pixel $p$ along ray $r$ is the integral of the reconstructed function:
$$ I(p) = \int f_r(p + r) dr = \int \sum_k w(p + r - v_k) f(v_k) dr $$
By switching summation and integral, the intensity becomes the sum of voxel densities weighted by the footprint (splatting kernel):
$$ I(p) = \sum_k f(v_k) \cdot \int w(p + r - v_k) dr $$
The term $\int w(p + r - v_k) dr$ is the footprint function $F(x,y)$, defined as the integral of the 3D kernel along the ray axis (z-axis):
$$ F(x,y) = \int w(x,y,z) dz $$
For a 3D Gaussian kernel $w(x,y,z) = d \exp(-x^2/a^2 - y^2/b^2 - z^2/c^2)$, if $a=b=c$, the resulting footprint is isotropic [S3, unofficial][S8, unofficial].

The contribution of a sample $s$ at $(x_s, y_s, z_s)$ with density $\rho(s)$ to an image plane pixel $(x,y)$ is:
$$ I_s(p) = \rho(s) F(x - x_s, y - y_s) $$
The total ray color is the sum over all samples:
$$ I(p) = \sum_s \rho(s) F(x - x_s, y - y_s) $$
[S11, unofficial]

**Steps**
1.  **Preprocessing:**
    *   Compute the generic 2D footprint table by integrating the 3D kernel $w(x,y,z)$ along the z-axis: $F(x,y) = \int w(x,y,z) dz$. Store this in a 2D texture or array [S13, unofficial][S14, unofficial].
    *   For perspective views, compute the view-transformed footprint table by mapping the generic table to the elliptical extent determined by the projection matrix [S14, unofficial].

2.  **Volume Traversal:**
    *   Determine the stack of volume slices to use for projection based on the viewing angle. If the angle is ~30 degrees, use the stack aligned at the x-axis; if ~70 degrees, use the stack aligned at the y-axis [S3, unofficial][S8, unofficial].
    *   Visit voxels in either back-to-front or front-to-back order. Back-to-front guarantees correct visibility; front-to-back is faster as it can stop when pixels are fully opaque [S3, unofficial][S4, unofficial].

3.  **Sheet Buffer Accumulation (Optional but Recommended):**
    *   To mitigate overlap artifacts, organize splats into cache-sheets aligned parallel to the volume face most parallel to the image plane [S2][S8, unofficial].
    *   For each sheet:
        1.  Add voxel kernels within the current sheet to the sheet buffer.
        2.  Transfer the sheet buffer to the compositing buffer.
        3.  Composite the sheet buffer with the compositing buffer using a compositing operator (e.g., front-to-back) [S3, unofficial][S8, unofficial].

4.  **Projection and Rasterization:**
    *   For each voxel $s$:
        1.  Transform the voxel center from object space to screen space $(x_s, y_s)$ [S11, unofficial].
        2.  Determine the screen-space extent of the footprint. For orthographic views, this is circular; for perspective, it is elliptical [S14, unofficial].
        3.  Identify all pixels within this extent.
        4.  For each pixel $(x,y)$ in the extent, calculate the offset from the center $(x-x_s, y-y_s)$.
        5.  Look up the weight $w(x,y)_s = F(x-x_s, y-y_s)$ from the footprint table. If using a view-transformed table, apply the inverse mapping $T^{-1}$ to find the corresponding point in the generic table [S11, unofficial][S14, unofficial].
        6.  Multiply the weight by the voxel's value $\rho(s)$ and accumulate it into the sheet/compositing buffer [S11, unofficial].

5.  **Final Compositing:**
    *   Composite all accumulated footprints into the final image using the chosen compositing order (front-to-back or back-to-front) [S13, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def footprint_evaluation(volume, view_matrix, footprint_table, image_width, image_height):
    # Initialize compositing buffer with zero color and opacity
    compositing_buffer = create_buffer(image_width, image_height, color=(0,0,0,0))
    
    # Determine traversal order and sheet alignment based on view_matrix
    # This is a simplified placeholder for the complex view-dependent logic
    sheets = determine_sheets(volume, view_matrix)
    
    for sheet in sheets:
        sheet_buffer = create_buffer(image_width, image_height, color=(0,0,0,0))
        
        for voxel in sheet:
            # 1. Project voxel center to screen space
            screen_pos = transform_to_screen(voxel.center, view_matrix)
            x_s, y_s = screen_pos.x, screen_pos.y
            
            # 2. Determine footprint extent
            # For orthographic: circular. For perspective: elliptical.
            # Here we assume a generic circular extent for simplicity, 
            # but in practice, an ellipse mapping is required for perspective.
            radius = footprint_table.radius
            min_x = int(max(0, x_s - radius))
            max_x = int(min(image_width, x_s + radius))
            min_y = int(max(0, y_s - radius))
            max_y = int(min(image_height, y_s + radius))
            
            # 3. Rasterize footprint
            for y in range(min_y, max_y):
                for x in range(min_x, max_x):
                    # Calculate offset from center
                    dx = x - x_s
                    dy = y - y_s
                    
                    # Look up weight from footprint table
                    # In perspective, dx,dy must be mapped through T^-1
                    weight = footprint_table.lookup(dx, dy)
                    
                    # Accumulate contribution
                    # Simple additive accumulation for sheet buffer
                    # Note: Correct compositing requires alpha blending
                    voxel_color = classify_and_shade(voxel)
                    sheet_buffer.add_pixel(x, y, voxel_color * weight)
        
        # 4. Composite sheet buffer into compositing buffer
        # Use front-to-back or back-to-front compositing operator
        compositing_buffer.composite(sheet_buffer)
        
    return compositing_buffer
```

**Parameters**
*   **Kernel Shape/Size:** Critical for quality. Larger footprints increase blurring (used for high pixel-to-voxel ratios); smaller sizes generate gaps [S3, unofficial][S8, unofficial]. A 3D Gaussian is a common choice [S8, unofficial].
*   **Footprint Table Size:** Small tables produce blocky images; large tables smooth details but require more memory [S14, unofficial].
*   **Interpolation Method:** Nearest-neighbor is fast but causes aliasing; bilinear interpolation produces smoother images [S14, unofficial].

**Edge Cases and Pitfalls**
*   **Perspective Projection:** The original algorithm is not well-suited for perspective projection because footprints become elliptical and vary per voxel, requiring complex view-transformed tables [S2][S8, unofficial].
*   **Overlapping Splats:** Standard splatting performs reconstruction and integration on a per-splat basis, resulting in incorrect compositing where splats overlap, particularly noticeable when traversal order changes [S5, unofficial]. This causes aliasing and inaccurate results [S3, unofficial][S8, unofficial].
*   **Popping Artifacts:** In the sheet-buffer method, popping artifacts occur when the orientation of the compositing sheets suddenly changes [S2][S9, unofficial].
*   **Aliasing:** Standard splatting fails to correctly render cases where volume sampling rate is higher than image sampling rate (e.g., orthographic projections of high-resolution volumes), causing severe spatial and temporal aliasing [S5, unofficial].
*   **Blurriness:** Gaussian kernels cut away high frequencies, resulting in blurry images for zoomed views [S3, unofficial][S8, unofficial].

## Subtopics

### [Antialiased Splatting with Footprint Alignment](1288-antialiased-splatting-with-footprint-alignment.md)
Antialiased Splatting with Footprint Alignment is a forward-mapping volume rendering technique that prevents sample-rate aliasing in perspective views by dynamically scaling splat sizes and attenuating splat energy for voxels beyond a critical distance. It sets itself apart from standard splatting by varying the kernel size and energy as a function of depth to match the diverging integration grid rays, ensuring the integration grid sampling frequency remains above twice the maximum volume raster frequency.

### [Separable Footprint (SF) Projector](2900-separable-footprint-sf-projector.md)
The Separable Footprint (SF) projector is a forward mapping algorithm for X-ray Computed Tomography (XCT) that calculates line integrals through a voxelized volume by explicitly modeling the finite width of both detector pixels and volume voxels. Unlike Siddon or Joseph methods, which treat voxels and pixels as infinitesimal lines, SF provides higher quantitative accuracy and avoids specific artifacts, at the cost of increased computational complexity.

### [Footprint Function Mechanism](4731-footprint-function-mechanism.md)
The Footprint Function Mechanism implements 3D spherically symmetric splatting kernels in volume rendering by reducing computational dimensionality from 3D to 2D. It projects volumetric data onto a 2D image plane by pre-computing the integration of the 3D kernel along one axis and storing the result as a 2D lookup table. This approach avoids per-pixel 3D kernel evaluations by relying on 2D table lookups and interpolation, as detailed in [Footprint Evaluation](1180-footprint-evaluation.md).

## Operating characteristics
*   **Time Complexity:** Splatting has a complexity of $O(k^2 n^3)$, where $k$ is the kernel size and $n^3$ is the voxel count, assuming every voxel is splatted exactly once [S5, unofficial]. This is inherently faster than ray casting, which has a complexity of at least $O(k^3 n^3)$ [S4, unofficial][S5, unofficial].
*   **Memory Complexity:** Requires storage for the volume grid, the footprint table, and the sheet/compositing buffers. The footprint table size depends on the kernel support and resolution [S14, unofficial].
*   **Measured Performance:** Splatting is attractive for efficiency due to pre-integrated reconstruction kernels, but achieving high image quality is more difficult than for other methods [S9, unofficial]. Good splatting results require as much CPU computing time as ray casting [S3, unofficial][S8, unofficial].
*   **Strengths:** Inherently faster than ray casting for large datasets; simple static parallel decomposition; easy to parallelize; supports scattered data (e.g., SPH) with sorting [S3, unofficial][S4, unofficial][S12, unofficial].
*   **Limitations:** Poor quality in original form; prone to aliasing and overlapping artifacts; blurring from Gaussian kernels; popping artifacts in sheet-buffer methods; complex handling of perspective projection [S3, unofficial][S5, unofficial][S8, unofficial].
*   **When to Use:** When rendering speed is prioritized over perfect compositing accuracy, or for interactive rendering of large datasets where object-order traversal offers cache benefits.
*   **When Not to Use:** When high fidelity, correct transparency compositing, or anti-aliasing is critical without additional techniques (like EWA splatting).

## Background
Footprint Evaluation, also known as Westover Splatting, was first described by L. Westover in 1990 in the paper "Footprint evaluation for volume rendering" [S11, unofficial][S13, unofficial]. It was introduced as a foundational algorithm for object-order rendering, reconstructing a continuous scalar field from discrete voxel samples using Gaussian kernels [S7, unofficial]. The method was initially designed for rendering regular grids on a CPU [S1, unofficial][S2]. It differs from ray casting by building the image voxel-by-voxel (object-order) rather than pixel-by-pixel (image-order) [S4, unofficial][S11, unofficial]. The algorithm has been extended to address quality issues, such as aliasing in perspective views and correct compositing of overlapping splats [S5, unofficial][S7, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S3] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S4] DTIC ADA363073: Perspective Splatting, https://archive.org/details/DTIC_ADA363073, fetched 2026-10-26 (unofficial)
[S5] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
[S6] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S7] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S8] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S9] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S10] (PDF) EWA volume splatting - ResearchGate, https://www.researchgate.net/publication/48546966_EWA_volume_splatting, fetched 2026-10-28 (unofficial)
[S11] PDF Volume Rendering - LSU, http://www.csc.lsu.edu/~karki/courses/SV/12-Splatting.pdf, fetched 2026-10-28 (unofficial)
[S12] Footprint Evaluation for Volume Rendering - SlideServe, https://www.slideserve.com/christopherivy/footprint-evaluation-for-volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-28 (unofficial)
[S13] Footprint Evaluation for Volume Rendering A Feedforward Approach, https://slidetodoc.com/footprint-evaluation-for-volume-rendering-a-feedforward-approach/, fetched 2026-10-28 (unofficial)
[S14] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S15] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S16] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
