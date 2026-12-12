# Colormap Application for Visualization

Also called: Colormap Classification, Colormap Visualization, Depth Colormap Application, Render Net Image

## Overview
Colormap Application for Visualization extracts specific render outputs (alpha, normal, depth, edge, curvature, or accumulated color) from a render package and maps scalar or vector values to a color palette to enhance perceptual distinction of features like density or geometry [S1, unofficial]. It differs from general classification by focusing on the post-processing of raw render buffers into perceptually meaningful color spaces, often involving normalization of non-RGB data (e.g., normals) before mapping [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A render package containing buffers for `rend_alpha`, `rend_normal`, `surf_depth`, `render` (accumulated color), and optionally `accumulation` (density/opacity integral) [S1, S2, unofficial].
- **Output:** A `net_image` tensor suitable for display or further analysis.

**Data Structures:**
- `render_items`: Dictionary mapping mode strings (`'alpha'`, `'normal'`, `'depth'`, `'edge'`, `'curvature'`, `'render'`) to corresponding render buffers [S1, unofficial].
- `render_mode`: String specifying the desired output type [S1, unofficial].
- `colormap`: Function or lookup table that maps scalar values to RGB colors [S1, unofficial].

**Steps:**
1. Retrieve the output mode string from `render_items[render_mode].lower()` [S1, unofficial].
2. Select the source buffer based on the mode: `'alpha'` uses `rend_alpha`, `'normal'` uses `rend_normal`, `'depth'` uses `surf_depth`, `'edge'` uses `render`, `'curvature'` uses `rend_normal`, and the default `'render'` mode uses `render` [S1, unofficial].
3. Normalize the selected buffer if required: For `'normal'` and `'curvature'`, the normal vectors are in $[-1, 1]$ [S1, unofficial]. Normalize to $[0, 1]$ using:
   $$
   \text{normalized} = \frac{\text{value} + 1}{2}
   $$
   [S1, unofficial].
4. For `'curvature'`, after normalizing normals to $[0, 1]$, apply a gradient map [S1, unofficial].
5. For `'edge'`, apply a gradient map to the `render` buffer [S1, unofficial].
6. For `'depth'`, apply a depth colormap to `surf_depth`, using the `accumulation` buffer for normalization to handle varying depth scales [S2, unofficial].
7. If the selected buffer is single-channel (shape[0]==1), apply the `colormap` function to map scalar values to RGB [S1, unofficial].
8. Return `net_image` [S1, unofficial].

**Parameters:**
- `render_mode`: String. Options: `'alpha'`, `'normal'`, `'depth'`, `'edge'`, `'curvature'`, `'render'` [S1, unofficial].
- `colormap`: Function mapping scalar values to RGB. Common choices include 'jet' or 'viridis' [S5, unofficial].
- Color mapping rule (semantic): In density visualization, red represents high-density parts and blue represents noise [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Normalization:** Normal and curvature modes require explicit normalization from $[-1, 1]$ to $[0, 1]$ before colormap application; failure to do so results in incorrect color mapping [S1, unofficial].
- **Single Channel:** The colormap application step is conditional on the buffer being single-channel [S1, unofficial].
- **Depth Normalization:** Depth values vary by scene scale, requiring normalization via the `accumulation` buffer [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_colormap_visualization(render_items, render_mode, colormap_func):
    """
    Applies a colormap to a specific render item for visualization.
    
    Args:
        render_items (dict): Dictionary containing render buffers.
            Keys: 'rend_alpha', 'rend_normal', 'surf_depth', 'render', 'accumulation'.
        render_mode (str): One of 'alpha', 'normal', 'depth', 'edge', 'curvature', 'render'.
        colormap_func (callable): Function that maps a scalar tensor to an RGB tensor.
        
    Returns:
        torch.Tensor: The visualized net_image.
    """
    mode = render_items[render_mode].lower()
    
    if mode == 'alpha':
        net_image = render_items['rend_alpha']
    elif mode == 'normal':
        net_image = render_items['rend_normal']
        net_image = (net_image + 1.0) / 2.0
    elif mode == 'depth':
        net_image = render_items['surf_depth']
        if 'accumulation' in render_items:
            net_image = net_image / render_items['accumulation']
    elif mode == 'edge':
        net_image = render_items['render']
        net_image = gradient_map(net_image)
    elif mode == 'curvature':
        net_image = render_items['rend_normal']
        net_image = (net_image + 1.0) / 2.0
        net_image = gradient_map(net_image)
    else:
        net_image = render_items['render']
        
    if net_image.shape[0] == 1:
        net_image = colormap_func(net_image.squeeze(0))
        
    return net_image

def gradient_map(image):
    # Standard Sobel gradient magnitude calculation [G]
    import torch
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
    gx = torch.nn.functional.conv2d(image, kernel_x, padding=1)
    gy = torch.nn.functional.conv2d(image, kernel_y, padding=1)
    return torch.sqrt(gx**2 + gy**2 + 1e-6)
```

## Subtopics

### [Depth Map Visualization Scaling](16843-depth-map-visualization-scaling.md)
Maps raw accumulated depth values to a normalized $[0, 1]$ range for qualitative visualization using a colormap. It is chosen when depth information needs to be perceptually uniform across varying scene scales.

### [Log-Space Transfer Function Mapping](20110-log-space-transfer-function-mapping.md)
Applies a logarithmic transformation to the data domain before mapping values to a colormap, preserving relative positions of control points across orders of magnitude. This method is distinct from linear transfer function mapping by compressing high dynamic range data, making it suitable for visualizing fields like density where values span several powers of ten. It builds on Colormap Application for Visualization.

### Proposal Depth Visualization
Visualizes the depth maps from each proposal network iteration for debugging and analysis [S2, unofficial]. It applies a depth colormap to the depth output from the i-th proposal network, using the accumulation for normalization [S2, unofficial].

### Froxel Overlay Visualization
Builds a texture overlay visualizing the froxel grid [S4, unofficial]. Mode 1 uses a hash function for unique colors per froxel [S4, unofficial]. Mode 2 uses a heatmap based on light counts [S4, unofficial]. Mode 0 disables the overlay [S4, unofficial]. Heatmap mode requires `FroxelLists.Counts`, `Offsets`, and `LightIndices` to be non-null [S4, unofficial].

### RGB-D Silhouette Visualization
Plots ground truth and rasterized RGB, Depth, and Silhouette/Diff images for visualization [S5, unofficial]. It calculates aspect ratio, creates a 2x3 subplot figure, and plots metrics using colormaps like 'jet' for depth with `vmin=0, vmax=6` [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of pixels, as it involves per-pixel normalization and colormap lookup [G].
- **Memory Complexity:** $O(N)$ for storing the output `net_image` [G].
- **Strengths:** Simple to implement; effective for highlighting specific features (density, normals) that are not visible in raw RGB [S3, unofficial].
- **Limitations:** Requires careful normalization of input data (e.g., normals) to avoid incorrect color mapping [S1, unofficial].
- **When to use:** When analyzing density variations in industrial scanning or debugging normal/depth outputs in volume rendering [S3, S5, unofficial].
- **When not to use:** When perceptual uniformity is not required and raw values are sufficient [G].

## Background
Originated in the context of volumetric rendering for industrial scanning, where density visualization is crucial for quality analysis [S3, unofficial]. The method is part of a broader family of visualization techniques that map scalar fields to color spaces to enhance feature detection [S3, unofficial]. It has been adapted for various rendering pipelines, including Froxel-based lighting systems [S4, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S3] What in the Graphics is Volumetric Rendering?!, https://www.3denginerd.com/blog/what-in-the-graphics-is-volumetric-rendering, fetched 2026-10-27 (unofficial)
[S4] ArminTajik/ue5-froxel-lighting, https://github.com/ArminTajik/ue5-froxel-lighting, fetched 2026-10-27 (unofficial)
[S5] spla-tam/SplaTAM, https://github.com/spla-tam/SplaTAM, fetched 2026-10-27 (unofficial)
