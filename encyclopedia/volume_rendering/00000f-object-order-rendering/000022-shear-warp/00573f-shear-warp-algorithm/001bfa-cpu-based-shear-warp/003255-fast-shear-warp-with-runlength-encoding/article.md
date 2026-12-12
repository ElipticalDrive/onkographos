# Fast Shear-Warp with Runlength Encoding

Also called: Fast shear-warp with RLE, Shear Warp with Run Length Encoding, Shear Warp Algorithm using RLE, Lacroute and Levoy

## Overview
Fast Shear-Warp with Runlength Encoding (RLE) is a high-performance software volume rendering algorithm that accelerates the Shear-Warp factorization by encoding voxel data and intermediate image pixels into run-length structures to skip transparent voxels and occluded pixels [S1, unofficial][S3]. It solves the performance bottleneck of standard shear-warp by exploiting spatial coherence in both object space (volume) and image space (screen), achieving sub-second rendering times for moderately sized datasets [S6]. Unlike standard shear-warp which processes every voxel, this method simultaneously traverses RLE-encoded voxel runs and pixel runs, skipping large blocks of empty or fully occluded data [S3]. It is distinct from [Simple Shear-Warp Algorithm](6736-simple-shear-warp-algorithm.md) by its explicit use of RLE compression for both volume and image data to enable early termination and skipping, whereas the simple version typically processes all voxels in the view direction [S1, unofficial][S3].

## How it works
The method combines the Shear-Warp factorization with Run-Length Encoding (RLE) to skip redundant data [S3]. It relies on a 1:1 ratio between pixels and voxels to apply RLE across object space (voxels) and image space (pixels) [S1, unofficial].

### Inputs and Outputs
*   **Input:** A 3D volume dataset (scalar values), a viewing direction (defined by a normalized vector), an opacity threshold (for classifying transparent vs. opaque voxels), and an opacity threshold for image pixels (for occlusion culling) [S3][S8, unofficial].
*   **Output:** A 2D screen image with composited colors and opacities [S1, unofficial].

### Data Structures
The algorithm requires pre-processing to build three view-independent RLE encodings of the volume, one for each major viewing axis (X, Y, Z) [S3]. This avoids transposing the volume during rendering [S3].

**Voxel RLE Structure:**
The volume is encoded into a linked list of runs [S8, unofficial]. Each run is defined by:
*   `VoxelData`: A pointer to an array of voxel values (scalars, normals, gradients) for opaque runs. For transparent runs, this is `NULL` [S8, unofficial].
*   `Length`: The number of voxels in the run. In VTK implementations, this is an unsigned char, capped at 254 to prevent overflow when incrementing [S8, unofficial]. If a run exceeds 254 voxels, it is split into multiple RLE entries [S8, unofficial].
*   **Run Types:** Two types of runs exist:
    1.  **Opaque Run:** Voxels with opacity > threshold (or scalar >= isoValue) [S8, unofficial]. Contains `VoxelData`.
    2.  **Transparent Run:** Voxels with opacity <= threshold. `VoxelData` is `NULL` [S8, unofficial].

The structure includes:
*   `LineRuns[jCount]`: An array of pointers to the first run of each scanline (j-dimension) in the slice [S8, unofficial].
*   `SliceRuns[currentRun]`: A flat array of all runs in the slice [S8, unofficial].
*   `VoxelData[voxelIndex]`: A flat array storing the actual voxel values for all opaque voxels [S8, unofficial].

**Image RLE Structure:**
Computed on-the-fly during rendering. For each opaque intermediate image pixel, an offset is stored to the next non-opaque pixel in the same scanline [S3]. This allows skipping runs of occluded pixels [S3].

### Numbered Steps

1.  **Preprocessing (RLE Construction):**
    *   Construct three RLE encodings of the volume, one for each principal axis (X, Y, Z) [S3].
    *   For each axis, iterate through the volume slices [S8, unofficial].
    *   Classify voxels as opaque or transparent based on the opacity threshold [S8, unofficial].
    *   Encode runs:
        *   If the voxel is opaque:
            *   If not currently in a transparent run and not the first voxel of the line:
                *   Finalize the previous run (set length, advance pointer) [S8, unofficial].
                *   Start a new opaque run.
            *   Add voxel data to `VoxelData` array.
        *   If the voxel is transparent:
            *   If not currently in an opaque run and not the first voxel of the line:
                *   Finalize the previous run [S8, unofficial].
                *   Start a new transparent run.
        *   Handle run length cap (254): If `currentIndex` reaches 254, finalize the current run and start a new one [S8, unofficial].
    *   Store `LineRuns` pointers for each scanline [S8, unofficial].

2.  **Select Encoding:**
    *   Based on the viewing direction, select the precomputed RLE encoding corresponding to the major viewing axis (permutation matrix P in shear-warp factorization) [S3].

3.  **Shear Phase:**
    *   Shear the selected encoded volume such that the rays become perpendicular to the volume slices [S2, unofficial].
    *   The shear matrix $S$ projects points in the permuted volume space onto the base plane (the face of the volume most parallel to the viewing plane) [S2, unofficial].
    *   For perspective projection, apply a shear and a scale so that slices get smaller as they move away from the viewpoint [S1, unofficial].

4.  **Traversal and Compositing (Simultaneous RLE Traversal):**
    *   Iterate through the sheared volume slices from back to front [S1, unofficial].
    *   For each slice, iterate through scanlines (j-dimension) [S8, unofficial].
    *   For each scanline, retrieve the active voxel run from `LineRuns` [S8, unofficial].
    *   Simultaneously traverse the voxel RLE and the image RLE:
        *   **Skip Transparent Voxels:** If the current voxel run is transparent, skip it entirely [S1, unofficial].
        *   **Skip Opaque Pixels:** If the current image pixel is opaque (occluded), skip it using the image RLE offset [S3].
        *   **Process Non-Skipped Voxels:**
            *   For non-skipped opaque voxel runs, execute a tightly-coded loop [S3].
            *   Sample voxel values using bilinear interpolation within the slice [S2, unofficial]. The resampling weights are the same for all voxels in a slice because the transformation is a translation [S3].
            *   Calculate the linear memory location for the current voxel: `location = vi + vj + vk` [S8, unofficial].
            *   Fetch scalar value: `voxelScalar = dptr[location]` [S8, unofficial].
            *   Apply shading using a lookup table [S3].
            *   Composite: Add color and opacity to the intermediate image pixel using back-to-front compositing [S1, unofficial].
            *   Update the image RLE: If the pixel becomes opaque, store an offset to the next non-opaque pixel [S3].

5.  **Warp Phase:**
    *   Warp the intermediate base-plane image into the final screen image using a general-purpose affine image warper with bilinear filtering [S3].
    *   The warp matrix $W$ transforms the volume-parallel base-plane image to the screen image [S2, unofficial].

### Formulas

**DVRI Interval Distance ($\Delta s$):**
The distance between samples along the ray is view-dependent:
$$ \Delta s = \sqrt{\left(\frac{dx}{dz}\right)^2 + \left(\frac{dy}{dz}\right)^2} + 1 $$
where $dx, dy, dz$ is the normalized viewing vector reordered such that $dz$ is the major viewing direction [S2, unofficial].

**Compositing:**
Standard front-to-back or back-to-front compositing is used for non-transparent voxels:
$$ C_\lambda(s_i) = C_\lambda(i\Delta s) $$
$$ \alpha(s_i) = \alpha(i\Delta s) $$
$$ f(s_i) = f(i\Delta s) $$
where $C_\lambda$ is color, $\alpha$ is opacity, and $f$ is the transfer function value [S2, unofficial].

### Parameters
*   **Opacity Threshold:** User-specified threshold defining transparent vs. non-transparent voxel runs [S3].
*   **IsoValue:** Float threshold for scalar-based isosurface extraction (voxels with scalar >= isoValue are opaque) [S8, unofficial].
*   **Voxel-to-Pixel Ratio:** Must be 1:1 [S1, unofficial].
*   **LL Optimizations (Optional):**
    *   Skip low-opacity (<0.05) voxels [S4].
    *   Skip nearly opaque (>0.95) pixels [S4].
    *   Monochrome imaging [S4].
    *   Orthographic projection [S4].

### Edge Cases and Pitfalls
*   **Aliasing:** Due to the 1:1 pixel-to-voxel ratio and bilinear interpolation (along X and Y only), zooming into the data can cause aliasing artifacts in columns [S1, unofficial].
*   **Nyquist Violation:** The Nyquist theorem is potentially violated for non-axis-aligned views because $\Delta s$ varies from 1.0 (axis-aligned) to 1.41 (edge-on) to 1.73 (corner-on), and supersampling along the ray is not possible [S2, unofficial].
*   **Artifacts at 45 Degrees:** Artifacts increase significantly when the view rotation approaches 45 degrees due to interpolation reducing to less accurate bilinear interpolation and varying ray sampling distance [S5, book].
*   **Run Length Overflow:** `currentIndex` is an unsigned char (max 255) [S8, unofficial]. The condition `currentIndex < 254` prevents overflow [S8, unofficial]. If a run exceeds 254 voxels, it is split into multiple RLE entries [S8, unofficial].
*   **First Voxel Handling:** The `i > 0` check prevents creating a zero-length run for the very first voxel of the slice. The final row end explicitly sets `activeRun->Length = currentIndex + 1` to capture the last run [S8, unofficial].
*   **Opacity Transfer Function Changes:** The RLE must be recomputed whenever the voxel classification function changes [S7].
*   **Opaque Pixel Coherence:** Effectiveness of opaque pixel skipping depends on coherence of opaque regions. If opaque regions are not coherent, skipping is less effective [S3].
*   **Volpack Viewport Limit:** Volpack limits rays to the number of pixels in the base plane. Larger viewports require bilinear interpolation of the base plane image after back-warping, resulting in low image quality if the viewport is significantly larger than the volume resolution [S2, unofficial].
*   **Zoom Blurring:** Only one interpolated value per voxel-slice 4-neighborhood, so zooming can only occur during warping, leading to blurring artifacts at zoom factors greater than 2 [S5, book].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Run:
    def __init__(self):
        self.length = 0
        self.voxel_data = None

class VoxelData:
    def __init__(self):
        self.value = 0
        self.encoded_normal = None
        self.gradient_magnitude = 0

def build_rle(volume, dim, axis, opacity_threshold):
    # Determine loop bounds and strides based on axis
    if axis == 0: # X
        i_count, j_count = dim[1], dim[2]
        vk, i_inc, j_inc = 0, dim[0], dim[0] * dim[1]
    elif axis == 1: # Y
        i_count, j_count = dim[2], dim[0]
        vk, i_inc, j_inc = 0, dim[0] * dim[1], 1
    else: # Z
        i_count, j_count = dim[0], dim[1]
        vk, i_inc, j_inc = 0, 1, dim[0]

    # Pass 1: Count runs and opaque voxels
    total_runs = 0
    opaque_voxels = 0
    for j in range(j_count):
        for i in range(i_count):
            location = vk + i * i_inc + j * j_inc
            scalar = volume[location]
            is_opaque = get_opacity(scalar, opacity_threshold) > opacity_threshold
            if is_opaque:
                opaque_voxels += 1
            # Simplified run counting logic matching [S8, unofficial]
            # ...
    
    # Allocate arrays
    line_runs = [None] * j_count
    slice_runs = [Run() for _ in range(total_runs)]
    voxel_data = [VoxelData() for _ in range(opaque_voxels)]
    
    # Pass 2: Encode runs
    run_idx = 0
    voxel_idx = 0
    current_index = 0
    transparent_run = False
    
    for j in range(j_count):
        line_runs[j] = slice_runs[run_idx]
        current_index = 0
        for i in range(i_count):
            location = vk + i * i_inc + j * j_inc
            scalar = volume[location]
            is_opaque = get_opacity(scalar, opacity_threshold) > opacity_threshold
            
            if is_opaque:
                if not transparent_run and i > 0 and current_index < 254:
                    current_index += 1
                else:
                    if i > 0:
                        slice_runs[run_idx].length = current_index + 1
                        run_idx += 1
                        current_index = 0
                    slice_runs[run_idx].voxel_data = voxel_data[voxel_idx]
                    transparent_run = False
                
                voxel_data[voxel_idx].value = scalar
                voxel_data[voxel_idx].encoded_normal = normals[location]
                voxel_data[voxel_idx].gradient_magnitude = gradients[location]
                voxel_idx += 1
            else:
                if transparent_run and i > 0 and current_index < 254:
                    current_index += 1
                else:
                    if i > 0:
                        slice_runs[run_idx].length = current_index + 1
                        run_idx += 1
                        current_index = 0
                    slice_runs[run_idx].voxel_data = None
                    transparent_run = True
        
        # End of row
        slice_runs[run_idx].length = current_index + 1
        run_idx += 1

    return line_runs, slice_runs, voxel_data

# Rendering: Composite using RLE
def composite_rle(line_runs, slice_runs, voxel_data, image_width, image_height, opacity_threshold):
    # Initialize image RLE (offsets)
    image_offsets = [0] * (image_width * image_height)
    
    for j in range(image_height):
        # Get active voxel run for this scanline
        active_voxel_run = line_runs[j]
        
        # Get active image pixel
        current_pixel = j * image_width
        
        while active_voxel_run is not None:
            # Check if voxel run is transparent
            if active_voxel_run.voxel_data is None:
                # Skip transparent voxels
                active_voxel_run = active_voxel_run.next
                continue
            
            # Check if current pixel is opaque (occluded)
            if is_pixel_opaque(current_pixel, image_offsets, opacity_threshold):
                # Skip opaque pixels using image RLE offset
                current_pixel += image_offsets[current_pixel]
                continue
            
            # Process voxel run
            for k in range(active_voxel_run.length):
                if k >= 254: # Handle split runs
                    break
                
                # Sample voxel
                voxel = active_voxel_run.voxel_data[k]
                color = apply_shading(voxel.value, voxel.encoded_normal)
                opacity = get_opacity(voxel.value, opacity_threshold)
                
                # Composite
                image_color, image_opacity = composite_pixel(current_pixel, color, opacity)
                
                # Update image RLE if pixel becomes opaque
                if image_opacity > opacity_threshold and not is_pixel_opaque(current_pixel, image_offsets, opacity_threshold):
                    # Calculate offset to next non-opaque pixel
                    offset = find_next_non_opaque(current_pixel, image_width, image_height, image_offsets, opacity_threshold)
                    image_offsets[current_pixel] = offset
                
                current_pixel += 1
            
            active_voxel_run = active_voxel_run.next

    return image_color, image_opacity
```

## Operating characteristics
*   **Time Complexity:** The algorithm is fast due to skipping transparent voxels and occluded pixels [S3]. Rendering time depends on the number of non-transparent voxels and non-opaque pixels [S3].
*   **Memory Complexity:** Requires three RLE encodings of the volume, one for each major viewing direction, tripling the memory required for runs [S5, book]. However, the RLE encoding saves considerable space compared to the original volume [S3].
*   **Measured Performance:** Enables framerates in excess of 10 frames/s on current PC processors for a $128^3$ volume [S5, book]. Achieves sub-second rendering times for moderately-sized datasets [S6].
*   **Scaling:** Performance degrades at off-axis views [S6]. Image quality degrades at off-axis views; this can be mitigated by using a volume with extra interpolated slices [S6].
*   **Strengths:** High performance, simple implementation, good quality at unity magnification [S6].
*   **Limitations:** Aliasing artifacts at zoom factors > 2 and near 45-degree views [S1, unofficial][S5, book]. Requires pre-classified opacities, making interactive transfer function variation challenging [S6]. Volpack limits rays to the number of pixels in the base plane, resulting in low image quality for large viewports [S2, unofficial].
*   **When to Use:** When high performance is required for moderately sized datasets and the viewing direction is known or changes slowly [S6]. Suitable for orthographic projections [S4].
*   **When Not to Use:** When high-quality off-axis views are needed [S6]. When large viewports are required [S2, unofficial].

## Background
*   **Origin:** Proposed by Lacroute and Levoy in 1994 [S2, unofficial][S4].
*   **History:** It was recognized as the fastest software renderer at the time [S2, unofficial]. An implementation was publicly distributed as the volpack package from Stanford University [S5, book].
*   **Usage:** Used in various volume rendering frameworks, including VTK [S8, unofficial].

## Sources
[S1] Visualization Lecture 11: VolVis Part 5-The Shear Warp Algorithm, Run Length Encoding, https://www.youtube.com/watch?v=IgwFJ1x_YbY, fetched 2026-10-27 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Fast Volume Rendering Using a Shear-warp Factorization of The Viewing ..., http://i.stanford.edu/pub/cstr/reports/csl/tr/95/678/CSL-TR-95-678.pdf, fetched 2026-11-04
[S4] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S6] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29
[S7] Shear Warp, https://www.cg.tuwien.ac.at/courses/Visualisierung/2002-2003/Beispiel2/2-BrucknerSt-SeemannR/index2.htm, fetched 2026-10-29
[S8] VTK_SHEAR_WARP_COMPOSITE_FUNCTION, https://davis.lbl.gov/Manuals/VTK-4.5/vtkVolumeShearWarpDataStructure_8h-source.html, fetched 2026-10-29 (unofficial)
