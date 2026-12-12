# Single-Atomic High-Quality Robust Variant (HQS1R)

Also called: Compute-based blending, High-Quality Shader, High-Quality Shader with Single Atomic Reduction, Robust high-quality shading with overflow protection

## Overview
HQS1R is a high-quality point cloud rendering method that reduces aliasing by blending overlapping points together, similar to mipmapping [S1]. It is a simplified, compute-based implementation of the blending algorithm from [BHZK05], designed to be faster than aliased `GL_POINTS` results while providing anti-aliasing [S1]. It sets itself apart from its siblings by using a single 64-bit atomic instruction per point in the fast path, with overflow protection via fallback buffers to prevent artifacts when more than 255 points contribute to a pixel [S1]. Unlike surface splatting [ZPVG01], it blends overlapping points without considering oriented disks with variable radii [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of points with 3D positions and RGB colors [S1].
*   **Output:** A final color buffer where overlapping points are averaged [S1].

**Data Structures:**
The method uses a custom framebuffer layout encoded in 64-bit integers [S1].

1.  **Main Buffer (`ssRGBA`):** A 64-bit integer per pixel [S1].
    *   Bits 0-15: Count [S1].
    *   Bits 16-31: Blue component [S1].
    *   Bits 32-47: Green component [S1].
    *   Bits 48-63: Red component [S1].
2.  **Fallback Buffers:** Two 64-bit integer buffers per pixel, used when the main buffer overflows [S1].
    *   `fallback[2 * pixelID + 0]`: Stores Red (bits 32-63) and Green (bits 0-31) [S1].
    *   `fallback[2 * pixelID + 1]`: Stores Blue (bits 32-63) and Alpha/Count (bits 0-31) [S1].

**Numbered Steps:**
The method requires two geometry passes and one screen pass for high-quality variations [S1].

1.  **Depth Pass:** Compute a depth map over all points [S1].
2.  **Render Pass:** For each point:
    a.  Transform the point to screen space and determine the pixel ID [S1].
    b.  Encode the point's color (r, g, b) and a count of 1 into a 64-bit integer `rgba` using the layout: `(r << 48) | (g << 32) | (b << 16) | 1` [S1].
    c.  Perform an atomic addition of `rgba` to `ssRGBA[pixelID]`, storing the previous value in `old` [S1].
    d.  Extract the lower 16 bits of `old` to get the previous count [S1].
    e.  Check if `count >= 255` [S1].
    f.  If true, an overflow condition is detected [S1].
    g.  If `count == 255` (the first thread to overflow), atomically exchange `ssRGBA[pixelID]` to 0 to reset the main buffer [S1].
    h.  Extract the previous color components from `old`: `r += (old >> 48) & 0xFFFF`, `g += (old >> 32) & 0xFFFF`, `b += (old >> 16) & 0xFFFF` [S1].
    i.  Set `a = 1` and add 255 to `a` to account for the points already counted in the buffer before reset [S1].
    j.  If overflow is detected, encode the accumulated color and count into two 64-bit integers: `rg = (r << 32) | g` and `ba = (b << 32) | a` [S1].
    k.  Write `rg` to `fallback[2 * pixelID + 0]` using `atomicAdd` [S1].
    l.  Write `ba` to `fallback[2 * pixelID + 1]` using `atomicAdd` [S1].
3.  **Resolve Pass:** Combine the results from the main buffer and fallback buffers to compute the average color [S1].
    a.  For each pixel, read `ssRGBA`, `fallback[2 * pixelID + 0]`, and `fallback[2 * pixelID + 1]` [S1].
    b.  Sum the counts and color components from all buffers [S1].
    c.  Divide the summed color components by the total count to get the average color [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations simulating GPU hardware primitives for valid Python execution
def atomic_add(buffer, index, value):
    old = buffer[index]
    buffer[index] += value
    return old

def atomic_exchange(buffer, index, new_value):
    old = buffer[index]
    buffer[index] = new_value
    return old

def transform_to_screen_space(position, view_proj_matrix):
    # Standard projection and view transformation
    return view_proj_matrix @ position

def pixel_id_from_screen(pos):
    # Map screen coordinates to integer pixel index
    return int(pos.x) + int(pos.y) * resolution_width

# Compute Shader: Render Pass
def render_pass(point_position, point_color, view_proj_matrix, ssRGBA, fallback):
    # Transform to screen space
    pos = transform_to_screen_space(point_position, view_proj_matrix)
    pixel_id = pixel_id_from_screen(pos)
    
    # Encode color and count into 64-bit integer
    # Layout: R(48-63), G(32-47), B(16-31), Count(0-15)
    r = point_color.r
    g = point_color.g
    b = point_color.b
    
    rgba = (r << 48) | (g << 32) | (b << 16) | 1
    
    # Atomic addition to main buffer
    old = atomic_add(ssRGBA, pixel_id, rgba)
    
    # Extract previous count
    count = old & 0xFFFF
    
    if count >= 255:
        # Overflow detected
        accumulated_r = 0
        accumulated_g = 0
        accumulated_b = 0
        accumulated_a = 1
        
        if count == 255:
            # First thread to overflow resets main buffer
            atomic_exchange(ssRGBA, pixel_id, 0)
            
            # Extract previous values from 'old'
            accumulated_r += (old >> 48) & 0xFFFF
            accumulated_g += (old >> 32) & 0xFFFF
            accumulated_b += (old >> 16) & 0xFFFF
            accumulated_a += 255
            
        # Encode accumulated values for fallback buffers
        # Fallback 0: R(32-63), G(0-31)
        # Fallback 1: B(32-63), A(0-31)
        rg = (accumulated_r << 32) | accumulated_g
        ba = (accumulated_b << 32) | accumulated_a
        
        # Write to fallback buffers
        atomic_add(fallback, 2 * pixel_id + 0, rg)
        atomic_add(fallback, 2 * pixel_id + 1, ba)

# Compute Shader: Resolve Pass
def resolve_pass(ssRGBA, fallback, resolution_width):
    final_colors = []
    for pixel_id in range(len(ssRGBA)):
        # Read main buffer
        main_val = ssRGBA[pixel_id]
        main_r = (main_val >> 48) & 0xFFFF
        main_g = (main_val >> 32) & 0xFFFF
        main_b = (main_val >> 16) & 0xFFFF
        main_a = main_val & 0xFFFF
        
        # Read fallback buffers
        rg_val = fallback[2 * pixel_id + 0]
        ba_val = fallback[2 * pixel_id + 1]
        
        fb_r = (rg_val >> 32) & 0xFFFF
        fb_g = rg_val & 0xFFFF
        fb_b = (ba_val >> 32) & 0xFFFF
        fb_a = ba_val & 0xFFFF
        
        # Sum counts and colors
        total_a = main_a + fb_a
        total_r = main_r + fb_r
        total_g = main_g + fb_g
        total_b = main_b + fb_b
        
        # Avoid division by zero
        if total_a == 0:
            final_colors.append((0, 0, 0))
            continue
        
        # Compute average (integer division as per source)
        avg_r = total_r // total_a
        avg_g = total_g // total_a
        avg_b = total_b // total_a
        
        final_colors.append((avg_r, avg_g, avg_b))
    
    return final_colors
```

**Parameters:**
*   **Bit Pattern:** 16 bits for Red, 16 bits for Green, 16 bits for Blue, 16 bits for Counter (Alpha/Count). Total 64 bits [S1].
*   **Overflow Threshold:** 255. If the counter reaches exactly 255, the current pixel's buffer is reset to zero and data is moved to fallback buffers [S1].

**Edge Cases and Pitfalls:**
*   **Overflow:** If more than 1023 points contribute to a pixel, the naive 18-18-18-10 bit pattern (used in HQS1×) overflows [S1]. The 16-16-16-16 pattern handles up to 255 points in the main buffer before falling back, with a safety margin of 65,536 - 256 counts [S1].
*   **Simultaneous Accesses:** The unused $2^{16} - 256$ counts serve as a safety margin for potentially several thousand simultaneously executing threads to detect the overflow [S1]. If more or significantly fewer than 65k simultaneous accesses to a pixel are expected, the bit pattern may be changed accordingly [S1].

## Subtopics

### Single-Atomic High-Quality Variant (HQS1x)
A variant of HQS that reduces atomic operations by encoding RGB channels and counter into a single 64-bit integer [S1]. It uses a 18-18-18-10 bit pattern, allowing a 10-bit counter to correctly compute the sum of up to 1023 points per pixel [S1]. However, this naive approach is prone to overflow artifacts when more than 1023 points contribute to a pixel's average color value, leading to strongly noticeable rendering artifacts in larger scenes [S1]. HQS1R is robust against these overflow artifacts compared to HQS1×, with negligible overhead [S1].

## Operating characteristics
*   **Time Complexity:** The method achieves higher frame rates than aliased `GL_POINTS` results while providing anti-aliasing [S1]. It requires two geometry passes and one screen pass for high-quality variations [S1].
*   **Memory Complexity:** Uses a 64-bit integer per pixel for the main buffer and two 64-bit integers per pixel for fallback buffers [S1].
*   **Strengths:** Reduces memory bandwidth usage compared to the standard HQS by updating the sum of colors and fragment counts with a single atomic instruction per point in the fast path [S1]. Robust against overflow artifacts [S1].
*   **Limitations:** Requires fallback buffers and additional logic to handle overflow, which adds complexity to the resolve pass [S1].
*   **When to use:** When rendering large point clouds with significant overlap, where anti-aliasing is required and performance is critical [S1].
*   **When not to use:** When the number of overlapping points per pixel is consistently low (less than 255), as the fallback mechanism adds overhead [S1].

## Background
HQS1R is a compute-based implementation of the blending algorithm from [BHZK05] [S1]. It was introduced to improve the performance of point cloud rendering by reducing the number of atomic operations and handling overflow robustly [S1]. The method is part of a broader effort to optimize compute-based point rendering techniques [S1].

## Sources
[S1] Rendering Point Clouds with Compute Shaders and Vertex Order Optimization, https://doi.org/10.1111/cgf.14345, fetched 2026-10-26
