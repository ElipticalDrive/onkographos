# Three-Pass GPU Point Rendering Pipeline
Also called: Hardware Accelerated Point Splatting Pipeline

## Overview
The Three-Pass GPU Point Rendering Pipeline is a hardware-accelerated method for rendering point clouds as splats, solving the problem of correct depth ordering and color accumulation for large numbers of discrete points [S1, unofficial]. It separates the computation into three distinct stages: depth estimation, weighted color accumulation, and normalization [S1, unofficial]. It builds on previous methods for hardware-accelerated point splatting [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ points, each defined by 3D position $\mathbf{p}_i$, color $\mathbf{c}_i$, and optional filter weight $w_i$ [S1, unofficial].
- Camera projection matrix $M$ and view parameters [G].
- Framebuffer dimensions $W \times H$ [G].

**Outputs:**
- A final color image where each pixel contains the weighted average color of visible splats [G].

**Data Structures:**
- Framebuffer: Standard RGBA buffer that stores the weighted color sum during the accumulation pass and the normalized color after the final pass [S1, unofficial].
- Depth Buffer: Standard depth buffer used for occlusion testing during the accumulation pass [G].

**Steps:**

1. **Depth Pass (Offset Depth Rendering):**
   Render a depth image of the scene. The depth values are slightly offset along the viewing rays to prevent z-fighting and ensure correct splat ordering [S1, unofficial].

   *Pseudocode for Offset Calculation:*
   ```python
   def pass_1_offset_depth(position_view, view_direction, offset_scale):
       # Compute depth slightly offset along the viewing ray
       depth = dot(view_direction, position_view) + offset_scale
       return depth
   ```

2. **Accumulation Pass (Weighted Splatting):**
   Draw splats using only depth tests with no depth buffer updates, while enabling color blending [S1, unofficial]. Accumulate color values in the framebuffer to compute the weighted sum [S1, unofficial].

   *Pseudocode for Fragment Shader (Accumulation):*
   ```python
   def pass_2_accumulate_splats(uv, sigma, weight, color, accum_color, accum_weight):
       # Evaluate filter at fragment coordinate uv
       filter_value = exp(-dot(uv, uv) / (2.0 * sigma * sigma))
       # Accumulate weighted color and filter weight
       contribution = color * weight * filter_value
       accum_color += contribution
       accum_weight += weight * filter_value
       return accum_color, accum_weight
   ```

3. **Normalization Pass:**
   Normalize color values by dividing through the accumulated filter weights [S1, unofficial].

   *Pseudocode for Normalization:*
   ```python
   def pass_3_normalize_colors(accum_color, accum_weight, epsilon):
       # Divide accumulated color by accumulated filter weights
       if accum_weight > epsilon:
           final_color = accum_color / accum_weight
       else:
           final_color = vec3(0.0)
       return final_color
   ```

**Parameters:**
- `offset_scale`: Small constant for depth offset along the viewing ray [G].
- `sigma`: Filter width controlling the splat shape [G].
- `epsilon`: Small constant to prevent division by zero during normalization [G].

**Edge Cases and Pitfalls:**
- **Numerical Ill-conditioning:** Computing the variance matrix for the resampling filter requires inverting the projective mapping $M_k$, which can be numerically ill-conditioned if a splat degenerates into a line segment [S1, unofficial].
- **Precision Loss:** Accumulating many splats in the framebuffer may cause floating-point precision loss; using higher-precision buffers or multiple accumulation targets mitigates this [G].

## Subtopics

### Standard Point Splatting Assembly
A core assembly step for standard point splatting, writing point colors to a canvas based on depth sorting and a fixed or implicit radius [S2, unofficial]. It initializes canvases for depth, color, label, and index, sorts points by depth, and iterates to write colors where the point's depth is less than the current depth at that pixel [S2, unofficial]. It creates a written mask to handle pixels not written to, setting their color, label, and index to default values [S2, unofficial].

### Compute Shader Point Rendering with Atomic Shading
A rendering technique using compute shaders and atomic operations to render points to screen buffers, solving aliasing and avoiding graphics pipeline inefficiencies [S3, unofficial]. It uses a depth buffer (32-bit unsigned integers) and color buffers (two 64-bit unsigned integers per pixel) [S3, unofficial]. Pass 1 projects points and stores the closest depth using atomic operations [S3, unofficial]. Pass 2 re-projects points and uses atomic add to accumulate color and a counter for points within an epsilon of the stored depth [S3, unofficial]. The final pass divides the summed color by the counter to produce the final color [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Hardware-accelerated using OpenGL points instead of quads or triangles [S1, unofficial].
- **Strengths:** Correct depth ordering, support for arbitrary filter weights, hardware acceleration [S1, unofficial].
- **Limitations:** Requires multiple passes [S1, unofficial].

## Background
The method is based on the work described in "Perspective Accurate Splatting" [S1, unofficial], which adapts hardware-accelerated point splatting techniques to modern GPUs [S1, unofficial]. It builds on previous methods for hardware-accelerated point splatting [S1, unofficial]. The use of OpenGL points instead of quads or triangles is a key optimization identified in this work [S1, unofficial].

## Sources
[S1] Perspective Accurate Splatting, http://infoscience.epfl.ch/record/149345, fetched 2026-10-26 (unofficial)
[S2] Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, https://github.com/Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, fetched 2026-10-28 (unofficial)
[S3] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
