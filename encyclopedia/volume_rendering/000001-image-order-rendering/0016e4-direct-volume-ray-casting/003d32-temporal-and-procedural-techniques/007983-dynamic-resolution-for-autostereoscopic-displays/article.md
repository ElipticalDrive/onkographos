# Dynamic Resolution for Autostereoscopic Displays

Also called: Adaptive View Resolution, Frame Rate Dependent Resolution

## Overview
Dynamic Resolution for Autostereoscopic Displays is a technique that adjusts the rendering resolution of individual views in a multiview lenticular display pipeline to maintain a target frame rate [S1]. It solves the performance bottleneck of rendering high-resolution volumetric data for every view by dynamically lowering the viewport size when fragment throughput is insufficient [S1]. It differs from static resolution methods by allowing the Nyquist rectangle to shrink below the Voronoi cell boundary, trading detail for frame rate without introducing aliasing artifacts [S1].

## How it works
The method operates on a multiview lenticular display system where the final image is composed by sampling Red, Green, and Blue components from different pre-rendered views [S1]. The system maintains a fixed maximum offscreen buffer size but adjusts the active rendering resolution of the views within that buffer based on runtime performance metrics [S1].

**Inputs and Outputs**
*   **Input:** Volumetric dataset, lenticular screen geometry (defining the number of views $\tilde{N}$), target frame rate threshold.
*   **Output:** A composite image mapped to the lenticular screen, where each subpixel displays a specific view.

**Data Structures**
1.  **Texture0 (Static View Map):** A texture storing the precalculated view number $n$ for each subpixel. The view number is fixed for each subpixel position. The view index $n$ is in the range $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].
2.  **Texture1 (Offscreen Buffer):** A buffer storing the rendered views. Its physical size is kept at the maximum resolution required for the highest quality setting, regardless of the current dynamic resolution [S1].

**Algorithm Steps**
1.  **Initialization:** Set the initial view resolution to the 1/3 orthogonal grid if processing resources are sufficient [S1].
2.  **Monitoring:** Monitor the current frame rate during rendering [S1].
3.  **Adaptation:** If the frame rate falls below a predefined threshold, lower the resolution of individual views by setting the viewport to a smaller size [S1].
4.  **Constraint:** Use the same resolution for all views in a frame to simplify implementation [S1].
5.  **Buffer Management:** Keep the offscreen buffer (texture1) at the maximum size needed; do not resize it during adaptation [S1].
6.  **Compositing:** For each normalized pixel coordinate $\vec{p}$ in the output image:
    *   Sample the view number $n$ from texture0.
    *   Sample the respective view from texture1 using bilinear interpolation according to the view number to get the pixel value [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
MAX_BUFFER_WIDTH = 1920  # Example maximum size
MAX_BUFFER_HEIGHT = 1080
TARGET_FRAME_RATE = 30.0
VIEW_COUNT = 9  # Example for a 9-view lenticular display

# Data Structures
# texture0: Precomputed map of view indices for each subpixel
# texture1: Offscreen buffer of size (MAX_BUFFER_WIDTH, MAX_BUFFER_HEIGHT)
# current_view_width: Integer, current active viewport width
# current_view_height: Integer, current active viewport height

def initialize():
    # Set initial resolution to 1/3 orthogonal grid if resources allow
    current_view_width = MAX_BUFFER_WIDTH // 3
    current_view_height = MAX_BUFFER_HEIGHT // 3
    return current_view_width, current_view_height

def render_views(volumetric_data, current_view_width, current_view_height):
    # Render each view into texture1
    # The viewport is set to (current_view_width, current_view_height)
    # for each view, but the buffer texture1 remains at MAX_BUFFER_SIZE.
    # The rendered view is placed in the appropriate region of texture1.
    for view_index in range(-VIEW_COUNT // 2, VIEW_COUNT // 2 + 1):
        set_viewport(current_view_width, current_view_height)
        render_volumetric_view(volumetric_data, view_index)
        copy_to_texture1(view_index)

def composite_image():
    # GPU Compositing Loop
    for each normalized pixel coordinate p in output_image:
        # Sample view number n from static texture0
        n = sample_texture0(p)
        
        # Sample the rendered view from texture1 using bilinear interpolation
        # The coordinates in texture1 are mapped based on n and p
        pixel_value = sample_texture1_bilinear(p, n)
        
        return pixel_value

def update_resolution(current_frame_rate, current_view_width, current_view_height):
    if current_frame_rate < TARGET_FRAME_RATE:
        # Lower resolution by reducing viewport size
        # Scale down dimensions, ensuring they remain valid
        current_view_width = max(1, current_view_width * 0.8)
        current_view_height = max(1, current_view_height * 0.8)
    else:
        # Restore resolution if resources are available
        # Note: Sources do not specify the exact restoration logic or step size [G]
        current_view_width = MAX_BUFFER_WIDTH
        current_view_height = MAX_BUFFER_HEIGHT
        
    return current_view_width, current_view_height
```

**Formulas**
The view index $n$ is assumed to be in the range $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].
The Nyquist frequency rectangle range of the orthogonal grid is fitted onto the Voronoi cell of the lattice [S1]. When resolution is lowered, the Nyquist rectangle becomes smaller and fits within the Voronoi cell, implying oversampling by the compositing process [S1].

**Parameters**
*   **Target Frame Rate Threshold:** Not given in the sources.
*   **Initial Resolution:** 1/3 orthogonal grid [S1].
*   **View Index Range:** $[-(\tilde{N} - 1)/2, (\tilde{N} - 1)/2]$ [S1].

**Edge Cases and Pitfalls**
*   **Bottleneck Dependency:** Lowering resolution does not guarantee a minimum frame rate if the bottleneck is vertex throughput rather than fragment throughput. Frame rate scales well with viewport size only when fragment throughput is the major bottleneck [S1].
*   **Aliasing vs. Detail:** Lowering resolution results in smaller Nyquist rectangles that fit within the Voronoi cell. This implies oversampling by the compositing process, which acts as low-pass filtering. This prevents aliasing artifacts but causes a loss of detail [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time per frame is proportional to the number of views $\tilde{N}$ and the viewport area (width $\times$ height) [S1].
*   **Memory Complexity:** Memory usage is dominated by the offscreen buffer (texture1), which is kept at the maximum size needed regardless of the current dynamic resolution [S1].
*   **Measured Performance:** Frame rate scales very well with viewport size when fragment throughput is the major bottleneck [S1].
*   **Strengths:** Prevents aliasing artifacts by ensuring the Nyquist rectangle fits within the Voronoi cell; allows dynamic adjustment of detail based on performance [S1].
*   **Limitations:** Does not guarantee minimum frame rate if vertex throughput is the bottleneck; results in loss of detail when resolution is lowered [S1].
*   **When to use:** When fragment throughput is the primary bottleneck and aliasing must be avoided [S1].
*   **When not to use:** When vertex throughput is the primary bottleneck [S1].

## Background
The method was proposed in 2009 by researchers focusing on GPU-accelerated volume rendering for autostereoscopic multiview lenticular displays [S1]. It builds on the principles of direct volume ray casting and multiview compositing [S1].

## Sources
[S1] Dynamic Resolution in GPU-Accelerated Volume Rendering to Autostereoscopic Multiview Lenticular Displays, https://doi.org/10.1155/2009/843753, fetched 2026-10-26
