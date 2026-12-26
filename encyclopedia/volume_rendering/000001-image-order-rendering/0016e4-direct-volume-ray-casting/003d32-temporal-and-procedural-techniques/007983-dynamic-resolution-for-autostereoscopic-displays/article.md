# Dynamic Resolution for Autostereoscopic Displays

Also called: Adaptive View Resolution, Frame Rate Dependent Resolution

## Overview
Dynamic Resolution for Autostereoscopic Displays adjusts the rendering resolution of individual views in a multiview lenticular display pipeline to maintain a target frame rate [S1]. It addresses the performance bottleneck of rendering high-resolution volumetric data for every view by dynamically lowering the viewport size when fragment throughput is insufficient [S1]. It differs from static resolution methods by allowing the Nyquist rectangle to shrink below the Voronoi cell boundary, trading detail for frame rate without introducing aliasing artifacts [S1].

## How it works
The method operates on a multiview lenticular display system where the final image is composed by sampling Red, Green, and Blue components from different pre-rendered views [S1]. The system maintains a fixed maximum offscreen buffer size but adjusts the active rendering resolution of the views within that buffer based on runtime performance metrics [S1].

**Inputs and Outputs**
*   **Input:** Volumetric dataset, lenticular screen geometry defining the total number of views $\tilde{N}$, and a predefined frame rate threshold for adaptation [S1].
*   **Output:** A composite image mapped to the lenticular screen, where each subpixel displays a specific view [S1].

**Data Structures**
1.  **Texture0 (Static View Map):** A texture storing the precalculated view number $n$ for each subpixel [S1]. The view number is fixed for each subpixel position [S1]. The view index $n$ is in the range $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].
2.  **Texture1 (Offscreen Buffer):** A buffer storing the rendered views [S1]. Its physical size is kept at the maximum resolution required for the highest quality setting, regardless of the current dynamic resolution [S1].

**Algorithm Steps**
1.  **Initialization:** Set the initial view resolution to the 1/3 orthogonal grid if processing resources are sufficient [S1].
2.  **Monitoring:** Monitor the current frame rate during rendering [S1].
3.  **Adaptation:** If the frame rate falls below a predefined threshold, lower the resolution of individual views by setting the viewport to a smaller size [S1].
4.  **Constraint:** Use the same resolution for all views in a frame to simplify implementation [S1].
5.  **Buffer Management:** Keep the offscreen buffer (texture1) at the maximum size needed; do not resize it during adaptation [S1].
6.  **Compositing:** For each normalized pixel coordinate $\vec{p}$ in the output image:
    *   Sample the view number $n$ from texture0 [S1].
    *   Sample the respective view from texture1 using bilinear interpolation according to equation (2) to get the pixel value [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize(max_width, max_height):
    # Set initial view resolution to 1/3 orthogonal grid if resources allow [S1]
    current_width = max_width // 3
    current_height = max_height // 3
    return current_width, current_height

def render_views(texture1, view_count, current_width, current_height):
    # Render each view into texture1 using the same resolution for all views [S1]
    half_count = view_count // 2
    for n in range(-half_count, half_count + 1):
        # Set viewport to (current_width, current_height) [S1]
        # Render volumetric data for view n into the corresponding region of texture1 [G]
        pass

def composite_image(texture0, texture1, output_width, output_height):
    # GPU Compositing Loop [S1]
    output_image = []
    for y in range(output_height):
        for x in range(output_width):
            # Normalized pixel coordinate p in output image [S1]
            p = (x / output_width, y / output_height)
            # Sample view number n from static texture0 [S1]
            n = texture0[int(p[0] * texture0.width), int(p[1] * texture0.height)]
            # Sample respective view from texture1 using bilinear interpolation [S1]
            # Equation (2) defines the coordinate mapping from p and n to texture1 [S1]
            pixel = bilinear_interpolate(texture1, p, n)
            output_image.append(pixel)
    return output_image

def bilinear_interpolate(buffer, p, n):
    # Map normalized coordinate p and view index n to buffer coordinates per Equation (2) [S1]
    # Standard bilinear interpolation logic [G]
    u, v = p
    # Coordinate transformation per source equation [S1]
    # Perform bilinear interpolation on buffer using transformed coordinates [G]
    return 0.0

def update_resolution(current_frame_rate, target_frame_rate, current_width, current_height, max_width, max_height):
    if current_frame_rate < target_frame_rate:
        # Lower resolution by reducing viewport size [S1]
        current_width = max(1, int(current_width * 0.8))
        current_height = max(1, int(current_height * 0.8))
    else:
        # Restore resolution when scene is static and resources available [S1]
        current_width = max_width
        current_height = max_height
    return current_width, current_height
```

**Formulas**
The view index $n$ is assumed to be in the range $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].
The Nyquist frequency rectangle range of the orthogonal grid is fitted onto the Voronoi cell of the lattice [S1]. When resolution is lowered, the Nyquist rectangle becomes smaller and fits within the Voronoi cell, implying oversampling by the compositing process [S1].

**Parameters**
*   **Target Frame Rate Threshold:** Predefined threshold used for adaptation [S1].
*   **Initial Resolution:** 1/3 orthogonal grid [S1].
*   **View Index Range:** $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].

**Edge Cases and Pitfalls**
*   **Bottleneck Dependency:** Lowering resolution does not guarantee a minimum frame rate if the bottleneck is vertex throughput rather than fragment throughput. Frame rate scales well with viewport size only when fragment throughput is the major bottleneck [S1].
*   **Aliasing vs. Detail:** Lowering resolution results in smaller Nyquist rectangles that fit within the Voronoi cell. This implies oversampling by the compositing process, which acts as low-pass filtering. This prevents aliasing artifacts but causes a loss of detail [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time per frame scales with the viewport area when fragment throughput is the bottleneck [S1].
*   **Memory Complexity:** Memory usage is dominated by the offscreen buffer (texture1), which is kept at the maximum size needed regardless of the current dynamic resolution [S1].
*   **Measured Performance:** Frame rate scales very well with viewport size when fragment throughput is the major bottleneck [S1].
*   **Strengths:** Prevents aliasing artifacts by ensuring the Nyquist rectangle fits within the Voronoi cell; allows dynamic adjustment of detail based on performance [S1].
*   **Limitations:** Does not guarantee minimum frame rate if vertex throughput is the bottleneck; results in loss of detail when resolution is lowered [S1].
*   **When to use:** When fragment throughput is the primary bottleneck and aliasing must be avoided [S1].
*   **When not to use:** When vertex throughput is the primary bottleneck [S1].

## Background
The technique is documented in a 2009 publication on GPU-accelerated volume rendering for autostereoscopic multiview lenticular displays [S1]. It builds on the principles of direct volume ray casting and multiview compositing [S1].

## Sources
[S1] Dynamic Resolution in GPU-Accelerated Volume Rendering to Autostereoscopic Multiview Lenticular Displays, https://doi.org/10.1155/2009/843753, fetched 2026-10-26
