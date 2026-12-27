# Parallel Projection Rendering

Also called: Parallel Projection Rendering 1

## Overview
Parallel Projection Rendering is an object-order volume rendering algorithm optimized for parallel viewing transformations, utilizing the Shear-Warp factorization to align voxel scanlines with pixel scanlines [S2]. It solves the performance bottleneck of standard ray-casting by exploiting spatial coherence in both the volume data and the intermediate image through run-length encoding, allowing transparent voxels and occluded pixels to be skipped efficiently [S2]. Unlike general shear-warp variants that handle perspective or dynamic transfer functions, this method assumes a static opacity transfer function and leverages the specific geometric property that all voxel slices share a uniform scale factor, enabling a one-to-one mapping between voxels and intermediate-image pixels [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume dataset $V$, a static opacity transfer function $T(v)$, and a parallel projection viewing transformation defined by shear, projection, and warp matrices [S2].
*   **Output:** A 2D rendered image [S2].

**Data Structures:**
1.  **Volume Data Structure:** The sheared and resampled volume is stored as run-length encoded (RLE) voxel scanlines [S1, unofficial]. Each scanline consists of two types of runs:
    *   **Transparent runs:** Voxels with opacity below a user-specified threshold [S1, unofficial].
    *   **Non-transparent runs:** Voxels with opacity at or above the threshold [S1, unofficial].
    *   **Layout:** Each non-transparent voxel entry consumes 4 bytes (typically the accumulated color/value), and each run header consumes 1 byte (encoding length/type) [S2].
2.  **Intermediate Image Data Structure:** The intermediate image (before the final 2D warp) is stored using a run-length encoded structure with offsets to skip occluded regions [S2].
    *   **Layout:** Each opaque pixel in the intermediate image scanline stores a pointer (or offset) to the next non-opaque pixel in that same scanline [S1, unofficial]. This allows the algorithm to skip over regions of the image that are already fully occluded by previously processed voxels [S2].

**Algorithm Steps:**
1.  **Shear and Resample:** Apply the shear transformation to the volume [S2]. For parallel projections, Property 3 of the shear-warp factorization allows choosing a unity scale factor for voxel slices, resulting in a one-to-one mapping between voxels in a scanline and pixels in the intermediate image scanline [S2].
2.  **Encode Volume:** Convert the resampled volume scanlines into RLE format, classifying voxels as transparent or non-transparent based on the opacity threshold [S1, unofficial].
3.  **Initialize Image:** Initialize the intermediate image buffer and skip structure, marking pixels as opaque or transparent based on the threshold [S1, unofficial].
4.  **Synchronous Traversal:** Traverse the volume and the intermediate image in synchrony, processing one slice at a time [S2].
    *   For each volume scanline and corresponding intermediate image scanline:
        *   Walk through the volume RLE runs.
        *   Walk through the intermediate image RLE runs.
        *   **Skip Transparent Voxels:** If the current volume run is transparent, advance the volume pointer without compositing [S1, unofficial].
        *   **Skip Occluded Pixels:** If the current intermediate image position is already opaque (indicated by the image skip pointer), jump to the next non-opaque pixel [S1, unofficial].
        *   **Composite:** For unskipped non-transparent voxel runs, perform compositing. Since all voxels in a slice are scaled by the same factor, the resampling weights for voxel values are identical for the entire scanline [S1, unofficial].
5.  **Warp:** Apply the 2D warp transformation to the intermediate image to produce the final view [S2].

**Formulas:**
*   **Property 3 (Parallel Projections):** Every voxel slice has the same scale factor $s$, which can be chosen arbitrarily. Setting $s = 1.0$ yields a one-to-one mapping between voxel scanline indices and intermediate-image pixel indices [S2].
*   **Thresholding:** The opacity transfer function is thresholded for RLE encoding: $f' = f$ whenever $f$ exceeds the threshold $\tau$, and $f' = 0$ otherwise [S2].
*   **Front-to-Back Compositing:** For each pixel $p$ in the intermediate image, the accumulated color $C_p$ and opacity $\alpha_p$ are updated as:
    $$\alpha_p' = \alpha_p + \alpha_v (1 - \alpha_p)$$
    $$C_p' = C_p + C_v \alpha_v (1 - \alpha_p)$$
    where $(C_v, \alpha_v)$ are the voxel's color and opacity [G].

**Parameters:**
*   **Opacity Threshold:** A user-specified value used to classify voxels as transparent or non-transparent for RLE encoding [S1, unofficial].
*   **Scale Factor:** For parallel projections, set to $1.0$ to ensure 1:1 voxel-to-pixel mapping [S2].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** The algorithm requires storing three run-length encoded copies of the volume in memory for optimal performance. If memory is insufficient, performance degrades [S2].
*   **Viewing Angle:** Rendering time increases as the rotation angle approaches 45 degrees because the intermediate image size increases, requiring more compositing operations [S2].
*   **Static Transfer Function:** The algorithm assumes the opacity transfer function does not change between renderings [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_projection_render(volume, opacity_threshold, width, height):
    # 1. Shear and Resample: Transform volume to intermediate space [G].
    # For parallel projection, scale factor is 1.0, yielding 1:1 voxel-to-pixel mapping [S2].
    sheared = shear_and_resample(volume, scale=1.0)

    # 2. Build Volume RLE: Classify voxels as transparent or non-transparent [S1, unofficial].
    vol_rle = []
    for slice in sheared:
        runs = []
        if not slice: continue
        curr_type = 'transparent' if slice[0].alpha < opacity_threshold else 'non-transparent'
        curr_len = 1
        curr_vals = [slice[0]]
        for v in slice[1:]:
            t = 'transparent' if v.alpha < opacity_threshold else 'non-transparent'
            if t == curr_type:
                curr_len += 1
                curr_vals.append(v)
            else:
                runs.append({'type': curr_type, 'len': curr_len, 'vals': curr_vals})
                curr_type, curr_len, curr_vals = t, 1, [v]
        runs.append({'type': curr_type, 'len': curr_len, 'vals': curr_vals})
        vol_rle.append(runs)

    # 3. Initialize Image Buffer & Skip Structure [S1, unofficial].
    img_buf = [{'c': [0.0, 0.0, 0.0], 'a': 0.0} for _ in range(width * height)]
    # Skip structure: each pixel points to the next non-opaque pixel index
    skip_ptr = [i + 1 if i + 1 < width else -1 for i in range(width)]

    # 4. Synchronous Traversal & Compositing [S2].
    for slice_runs in vol_rle:
        img_idx = 0
        for run in slice_runs:
            if run['type'] == 'transparent':
                img_idx += run['len']
                continue
            # Process non-transparent run
            for k in range(run['len']):
                if img_idx >= width:
                    break
                # Skip occluded pixels using image RLE pointers [S2]
                while img_idx != -1 and img_buf[img_idx]['a'] >= opacity_threshold:
                    nxt = skip_ptr[img_idx]
                    img_idx = nxt if nxt != -1 else -1
                if img_idx == -1:
                    break
                # Composite voxel into image [G]
                v = run['vals'][k]
                c_v, a_v = v.c, v.a
                c_i, a_i = img_buf[img_idx]['c'], img_buf[img_idx]['a']
                new_a = a_i + a_v * (1.0 - a_i)
                new_c = [c_i[j] + c_v[j] * a_v * (1.0 - a_i) for j in range(3)]
                img_buf[img_idx] = {'c': new_c, 'a': new_a}
                # Update skip pointer if pixel becomes opaque [G]
                if new_a >= opacity_threshold:
                    next_idx = img_idx + 1 if img_idx + 1 < width else -1
                    if next_idx != -1:
                        skip_ptr[img_idx] = skip_ptr[next_idx]
                    else:
                        skip_ptr[img_idx] = -1
                img_idx += 1

    # 5. Warp: Apply 2D warp to map intermediate image to final screen coordinates [S2].
    final_image = apply_2d_warp(img_buf, width, height)
    return final_image

def shear_and_resample(vol, scale):
    # Geometric shear and resampling into intermediate space [G]
    return vol

def apply_2d_warp(buf, w, h):
    # 2D coordinate transformation to final view [G]
    return buf
```

## Subtopics

### [Displaced Parallel Projection for Stereoscopic Volume Rendering](18500-displaced-parallel-projection-for-stereoscopic-volume-render.md)
A viewing geometry for parallel stereoscopic imaging that generates left and right eye views by exploiting geometric coherence, reducing rendering time by 70-80% compared to independent renders. It differs from standard parallel projection by displacing the centers of projection asymmetrically to maintain a fixed center of rotation, allowing the right-eye image to be derived from the left-eye view-transformed data with minimal additional computation.

## Operating characteristics
*   **Time Complexity:** The algorithm traverses the volume and image in synchrony, skipping transparent and occluded regions [S2]. The warp step typically takes 10-20% of the total rendering time [S2].
*   **Memory Complexity:** Requires storage for three run-length encoded copies of the volume [S2]. For a $256 \times 256 \times 226$ dataset, this totals 9.8 Mbytes [S2]. Each copy uses 4 bytes per non-transparent voxel and 1 byte per run [S2].
*   **Measured Performance:**
    *   On an SGI Indigo R4000, the algorithm renders a $128 \times 128 \times 109$ ('brainsmall') dataset in an average of 0.4 seconds [S2].
    *   On an SGI Indigo R4000, the algorithm renders a $128 \times 128 \times 113$ ('headsmall') dataset in an average of 0.4 seconds [S2].
    *   On an SGI Indigo workstation, a $256^3$ voxel medical dataset is rendered in one second [S2].
    *   This is at least five times faster than previous algorithms on comparable hardware [S2].
*   **Strengths:**
    *   Significant speedup over previous algorithms due to spatial coherence exploitation [S2].
    *   No performance degradation when the major viewing axis changes, provided memory constraints are met [S2].
    *   Minimal loss of image quality compared to subsampling methods [S2].
*   **Limitations:**
    *   Requires static opacity transfer function [S2].
    *   Color renderings take roughly twice as long as grayscale renderings [S2].
    *   Performance varies with viewpoint; effectiveness of coherence optimizations depends on the specific view [S2].

## Background
The Parallel Projection Rendering algorithm was developed as part of the Shear-Warp factorization framework by Lacroute and Levoy [S1, unofficial][S2]. It was introduced in the technical report "Fast Volume Rendering Using a Shear-warp Factorization of The Viewing Transformation" (CSL-TR-95-678) [S2]. The method extends earlier volume rendering techniques by incorporating spatial data structures (RLE) to handle unclassified volumes efficiently and supports mixed volumes and geometry [S2]. It is a foundational component of interactive volume visualization tools, particularly in medical imaging, where fast rendering of large datasets is critical [S2].

## Sources
[S1] Shear-Warp Volume Rendering - Computer Science, https://www.cs.unh.edu/~cs880/lectureNotes/ShearWarp.color.pdf, fetched 2026-10-27 (unofficial)
[S2] Fast Volume Rendering Using a Shear-warp Factorization of The Viewing Transformation, http://i.stanford.edu/pub/cstr/reports/csl/tr/95/678/CSL-TR-95-678.pdf, fetched 2026-11-04
