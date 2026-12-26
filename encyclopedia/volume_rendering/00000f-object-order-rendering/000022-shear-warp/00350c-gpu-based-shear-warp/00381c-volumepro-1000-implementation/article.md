# VolumePro 1000 Implementation

Also called: VolumePro 1000

## Overview
The VolumePro 1000 is a specialized hardware accelerator that implements **shear-image order ray casting**, a method that eliminates the intermediate image and final warp step of the traditional shear-warp algorithm while preserving its memory access efficiency [S1, unofficial][S3, book]. It solves the problem of high-performance volume rendering by maintaining ray/sample alignment with pixel centers, thereby avoiding the quality degradation associated with the final warp step in standard shear-warp factorizations [S2, unofficial]. Unlike its predecessor, the VolumePro 500, which used the traditional shear-warp factorization, the VolumePro 1000 explicitly decomposes the viewing transformation to keep slices parallel to the base plane while casting rays directly through pixel centers [S2, unofficial].

## How it works
The VolumePro 1000 uses a novel factorization of the viewing matrix termed shear-image order ray casting [S1, unofficial]. The method operates on a 3D volume dataset and produces a 2D image [G].

### Data Structures
*   **Volume Data:** 3D grid of voxels. Supports up to four fields per voxel, each associated with its own lookup table [S2, unofficial].
*   **Lookup Tables (LUTs):** Cascaded LUTs combined by a hierarchy of arithmetic-logic units for classification [S2, unofficial].
*   **Depth Buffers:** Used for polygon embedding. Supports dual depth buffers for multiple translucent polygons [S2, unofficial].
*   **Color Buffers:** Stores the blended color output [S2, unofficial].

### Algorithm Steps
1.  **Transformation Decomposition:** Decompose the 3D viewing transformation into two matrices [S2, unofficial]:
    *   $M_{voxel \to sample}$: Transforms voxel coordinates to an intermediate coordinate system called **sample space**.
    *   $M_{depth}$: Adjusts the depth values of sample points to reflect their distance from the image plane [S2, unofficial].
    *   Sample space is coherent with image and voxel space [S2, unofficial].
2.  **Slice Generation and Shifting:** Generate additional interpolated slices in-between original voxel slices [S2, unofficial]. Shift these slices with sub-pixel accuracy to avoid popping artifacts and keep ray/sample spacing constant, even for anisotropic and sheared volumes [S2, unofficial].
3.  **Ray Casting:** Cast rays directly through the centers of pixels on the base plane [S2, unofficial]. Keep the slices parallel to the base plane, similar to 2D texture mapping methods [S2, unofficial].
4.  **Resampling and Interpolation:** Perform tri-linear interpolation of volume data in object-space to ensure high memory coherence [S2, unofficial].
5.  **Gradient Estimation:** Compute gradient vectors in hardware during resampling [S2, unofficial].
6.  **Shading:** Apply Phong shading calculations [S2, unofficial]. Use a lighting space to ensure correct gradient and Phong shading calculations for sheared and anisotropic data [S2, unofficial].
7.  **Classification:** Apply pre- or post-classification via cross-connected classification and interpolation stages [S2, unofficial]. Support opacity correction and gradient magnitude modulation of opacity [S2, unofficial].
8.  **Compositing:** Composite the volume data along the ray [S2, unofficial]. Support early ray termination for increased performance [S2, unofficial].
9.  **Space Leaping:** Implement geometry-based space leaping to skip empty regions [S2, unofficial].
10. **Polygon Embedding (Optional):** If polygons are to be embedded, use multiple rendering passes [S2, unofficial]:
    *   **Pass 1:** Render polygons into the depth buffer [S2, unofficial]. Cast rays from the image plane to the depth buffer [S2, unofficial]. Blend the color buffers of the polygon and volume rendering [S2, unofficial].
    *   **Pass 2:** Initialize rays with the blending result [S2, unofficial]. Start rays at the depth buffer and end at the background to render the portion of the volume behind the polygon [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_pro_1000_render(volume, view_matrix, polygons=None, width=512, height=512):
    # 1. Decompose View Matrix into M_voxel_to_sample and M_depth [G]
    M_voxel_to_sample, M_depth = decompose_view_matrix(view_matrix)
    
    # 2. Generate Interpolated Slices and shift with sub-pixel accuracy [S2, unofficial]
    slices = generate_interpolated_slices(volume, M_voxel_to_sample)
    
    # 3. Initialize Output Buffers
    color_buffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(height * width)]
    depth_buffer = [0.0] * (height * width)
    
    # 4. Polygon Embedding Passes (if polygons exist) [S2, unofficial]
    if polygons:
        # Pass 1: Render polygons into depth buffer
        for poly in polygons:
            for x, y in poly.screen_projection():
                d = poly.depth_at(x, y)
                idx = y * width + x
                if d < depth_buffer[idx]:
                    depth_buffer[idx] = d
                    
        # Cast rays from image plane to depth buffer and blend
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                ray_origin = pixel_center(x, y)
                ray_direction = compute_ray_direction(x, y, view_matrix)
                start_depth = depth_buffer[idx]
                
                color, alpha = cast_ray_and_blend(
                    volume, ray_origin, ray_direction, 
                    start_depth, M_voxel_to_sample, M_depth, 
                    classification_lut, shading_lut
                )
                # Blend polygon and volume color buffers
                color_buffer[idx] = blend(color_buffer[idx], color, alpha)
        
        # Pass 2: Render volume behind polygon
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                ray_origin = pixel_center(x, y)
                ray_direction = compute_ray_direction(x, y, view_matrix)
                start_depth = depth_buffer[idx]
                end_depth = far_plane
                initial_color = color_buffer[idx]
                
                color, alpha = cast_ray_behind_polygon(
                    volume, ray_origin, ray_direction,
                    start_depth, end_depth, M_voxel_to_sample, M_depth,
                    classification_lut, shading_lut,
                    initial_color
                )
                color_buffer[idx] = color
                
    else:
        # Standard Volume Rendering
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                ray_origin = pixel_center(x, y)
                ray_direction = compute_ray_direction(x, y, view_matrix)
                
                color, alpha = cast_ray(
                    volume, ray_origin, ray_direction,
                    M_voxel_to_sample, M_depth,
                    classification_lut, shading_lut
                )
                color_buffer[idx] = color
                
    return color_buffer

def cast_ray(volume, origin, direction, M_voxel_to_sample, M_depth, 
             classification_lut, shading_lut):
    # Transform ray to sample space
    ray_in_sample_space = transform_ray(origin, direction, M_voxel_to_sample)
    
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    
    for sample in ray_in_sample_space:
        # Empty space skipping [S1, unofficial]
        if is_empty(sample, volume):
            continue
            
        value = tri_linear_interpolate(volume, sample)
        gradient = compute_gradient(volume, sample)
        color, opacity = classify(value, gradient, classification_lut)
        shaded_color = phong_shading(color, gradient, shading_lut)
        
        # Opacity correction and gradient magnitude modulation [S2, unofficial]
        alpha_contribution = opacity * opacity_correction(gradient)
        
        # Early ray termination [S1, unofficial]
        if accumulated_alpha >= 1.0:
            break
            
        # Front-to-back compositing
        new_alpha = accumulated_alpha + alpha_contribution * (1.0 - accumulated_alpha)
        if new_alpha > 0.0:
            accumulated_color = [
                shaded_color[i] * alpha_contribution * (1.0 - accumulated_alpha) + accumulated_color[i] * accumulated_alpha
                for i in range(4)
            ]
        accumulated_alpha = new_alpha
        
    return accumulated_color, accumulated_alpha

# Helper definitions (standard graphics operations [G])
def decompose_view_matrix(V):
    # Decompose 3D viewing transformation into M_voxel_to_sample and M_depth [S2, unofficial]
    return V, V
def generate_interpolated_slices(vol, M):
    # Generate additional interpolated slices between original voxel slices and shift with sub-pixel accuracy [S2, unofficial]
    return [s for s in vol]
def pixel_center(x, y): return (x + 0.5, y + 0.5, 0.0)
def compute_ray_direction(x, y, V): return (0.0, 0.0, 1.0)
def render_polygons_to_depth_buffer(polys, depth_buf, w, h):
    for p in polys:
        for x, y in p.screen_projection():
            d = p.depth_at(x, y)
            if d < depth_buf[y*w+x]: depth_buf[y*w+x] = d
def cast_ray_and_blend(vol, orig, dir, start_d, M_vts, M_d, lut_c, lut_s):
    return cast_ray(vol, orig, dir, M_vts, M_d, lut_c, lut_s)
def blend(c1, c2, a): return [c1[i] + c2[i] * a for i in range(4)]
def cast_ray_behind_polygon(vol, orig, dir, start_d, end_d, M_vts, M_d, lut_c, lut_s, init_c):
    c, a = cast_ray(vol, orig, dir, M_vts, M_d, lut_c, lut_s)
    return [init_c[i] + c[i] * (1.0 - init_c[3]) for i in range(4)], init_c[3] + a * (1.0 - init_c[3])
def transform_ray(orig, dir, M): return (orig[0], orig[1], orig[2]), (dir[0], dir[1], dir[2])
def is_empty(sample, vol): return vol[sample] == 0.0
def tri_linear_interpolate(vol, sample): return vol[sample]
def compute_gradient(vol, sample): return (0.0, 0.0, 0.0)
def classify(val, grad, lut): return (1.0, 1.0, 1.0, 0.5), 0.5
def phong_shading(col, grad, lut): return col
def opacity_correction(grad): return 1.0
```

### Parameters
*   **Performance:** Capable of rendering up to $10^9$ samples per second [S1, unofficial][S2, unofficial][S3, book].
*   **Resolution:** Anticipated to render a $256^3$ dataset at interactive framerates (based on VIZARD II board capabilities, predecessor context) [S1, unofficial].
*   **Fields per Voxel:** Up to four fields, each with its own lookup table [S2, unofficial].

### Edge Cases and Pitfalls
*   **Anisotropic Data:** Requires careful handling of gradient and Phong shading calculations using lighting space to ensure correctness [S2, unofficial].
*   **Popping Artifacts:** Avoided by generating additional interpolated slices and shifting them with sub-pixel accuracy [S2, unofficial].
*   **Polygon Embedding:** Requires multiple rendering passes and dual depth buffers for multiple translucent polygons [S2, unofficial].

## Operating characteristics
*   **Performance:** Capable of rendering up to $10^9$ samples per second [S1, unofficial][S2, unofficial][S3, book].
*   **Memory Access:** Preserves memory access efficiency of shear-warp by keeping slices parallel to the base plane and performing resampling in object-space [S1, unofficial][S2, unofficial][S3, book].
*   **Image Quality:** Higher image quality than traditional shear-warp factorization because samples are aligned along viewing rays from image plane pixels, eliminating the need for a final warp step [S2, unofficial].

## Background
The VolumePro 1000 is the successor to the VolumePro 500 [S1, unofficial][S3, book]. Images are courtesy of Yin Wu and Jan Hardenbergh from TeraRecon Inc., and the method is described by Wu et al. [Wu et al. 2003] [S2, unofficial]. The VIZARD II board, a predecessor, was anticipated to render a $256^3$ dataset at interactive framerates [S1, unofficial]. The method was introduced to address the limitations of the shear-warp algorithm, specifically the quality loss from the final warp step [S1, unofficial][S3, book].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
