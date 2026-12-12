# Grid Visualization with Thresholding

Also called: 3D Point Cloud Visualization, 3D Scatter Plot Visualization, Thresholded Grid Visualization

## Overview

Grid Visualization with Thresholding converts a 3D scalar or Gaussian grid into a 3D scatter plot by filtering voxels based on opacity and gradient magnitude, then rendering the surviving cells as points [S1, S2, unofficial]. It treats the volume as a discrete set of filtered entities rather than a continuous surface [S1, S2, unofficial]. This method is primarily used for quick inspection of sparse data, noise removal, and educational visualization where interactive rotation and tilt are prioritized over photorealistic rendering [S1, S3, unofficial].

## How it works

### Inputs and Outputs
- **Inputs**: 
  - `grid_cells`: A tensor containing scalar values (e.g., opacity, density) [S1, unofficial].
  - `gradients`: (Optional) A tensor containing gradient vectors [S1, unofficial].
  - `scales`: (Optional) A scalar or array representing Gaussian scales for point sizing [S2, unofficial].
  - `threshold`: Opacity threshold for filtering. Default: $0.0$ [S1, unofficial].
  - `do_threshold`: Boolean flag to enable opacity thresholding. Default: `True` [S1, unofficial].
  - `clean_strays`: Boolean flag to enable noise cleaning. Default: `False` [S1, unofficial].
  - `gradient_norm_threshold`: Fixed threshold for gradient magnitude filtering. Default: $3.0 \times 10^{-6}$ [S1, unofficial].
- **Outputs**: 
  - A list of 3D coordinates, RGB colors, and point sizes ready for scatter plot rendering [S1, S2, unofficial].

### Data Structures
The primary data structure is a 3D grid tensor [S1, unofficial]. During processing, active voxels are extracted into parallel arrays:
- `coords`: Array of $(x, y, z)$ indices for active voxels.
- `colors`: Array of RGB values for active voxels.
- `opacities`: Array of alpha values for active voxels.
- `sizes`: Array of point sizes for active voxels [S2, unofficial].

### Steps

1. **Load Grid**: Load the `grid_cells` tensor onto the compute device [S1, unofficial].
2. **Gradient Filtering (Optional)**: If gradient data exists and thresholding is enabled, compute the gradient norm for each voxel and zero out cells where $\|\nabla V\| < 3.0 \times 10^{-6}$ [S1, unofficial].
3. **Clipping**: Clip the grid values to the range $[0, 1]$ to ensure valid opacity values [S1, unofficial].
4. **Opacity Thresholding**: If `do_threshold` is `True`, set alpha values to $0$ where opacity $< threshold$, and set alpha values to $1$ where opacity $\ge threshold$ [S1, unofficial].
5. **Noise Cleaning (Optional)**: If `clean_strays` is `True`, apply convolution-based noise removal twice with different parameters: kernel size $3$ with radius $1$, followed by kernel size $7$ with radius $3$ [S1, unofficial].
6. **Extraction**: Extract coordinates and RGB values for all cells where alpha $> 0$ [S1, unofficial].
7. **Sorting**: Sort the extracted points by opacity in ascending order (transparent points first) using `np.argsort(opacities)` [S2, unofficial].
8. **Sizing**: Calculate point sizes using `sizes = mean(scales) * 200` [S2, unofficial].
9. **Rendering**: Plot the coordinates, colors, and sizes using a 3D scatter plot library such as Matplotlib or Plotly [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.ndimage import uniform_filter

def grid_visualization_with_thresholding(
    grid_cells,
    gradients=None,
    scales=None,
    threshold=0.0,
    do_threshold=True,
    clean_strays=False,
    gradient_norm_threshold=3.0e-6
):
    """Visualize 3D grid cells as a thresholded scatter plot.
    
    Parameters:
    - grid_cells: np.ndarray, shape (D, H, W), scalar values.
    - gradients: np.ndarray, shape (D, H, W, 3), optional gradient vectors.
    - scales: np.ndarray or float, optional Gaussian scales for point size.
    - threshold: float, opacity threshold.
    - do_threshold: bool, whether to apply opacity thresholding.
    - clean_strays: bool, whether to remove noise.
    - gradient_norm_threshold: float, gradient norm cutoff.
    
    Returns:
    - coords: list of (x,y,z) tuples.
    - colors: list of RGB tuples.
    - sizes: list of float sizes.
    """
    grid = np.asarray(grid_cells, dtype=np.float32)
    
    # Step 2: Gradient Filtering
    if gradients is not None:
        grad_norms = np.linalg.norm(gradients, axis=-1)
        grid[grad_norms < gradient_norm_threshold] = 0.0
        
    # Step 3: Clipping
    grid = np.clip(grid, 0.0, 1.0)
    
    # Step 4: Opacity Thresholding
    if do_threshold:
        alpha = grid.copy()
        alpha[alpha < threshold] = 0.0
        alpha[alpha >= threshold] = 1.0
        grid = alpha
        
    # Step 5: Noise Cleaning
    if clean_strays:
        # Standard mean filter approximation since exact kernel is unspecified [G]
        grid = uniform_filter(grid, size=3)
        grid = uniform_filter(grid, size=7)
        
    # Step 6: Extraction
    active_mask = grid > 0
    if not np.any(active_mask):
        return [], [], []
        
    coords = np.argwhere(active_mask).tolist()
    values = grid[active_mask]
    
    # Step 7: Sorting by opacity (ascending)
    sorted_indices = np.argsort(values)
    coords = [coords[i] for i in sorted_indices]
    values = values[sorted_indices]
    
    # Step 8: Sizing
    if scales is not None:
        scale_val = np.mean(scales) if isinstance(scales, np.ndarray) else scales
        sizes = [float(scale_val) * 200.0] * len(coords)
    else:
        sizes = [1.0] * len(coords)
        
    # Step 9: Rendering preparation
    colors = values.tolist()
    
    return coords, colors, sizes
```

### Parameters and Typical Values
- `threshold`: $0.0$ (Default). Set higher to remove low-opacity noise [S1, unofficial].
- `gradient_norm_threshold`: $3.0 \times 10^{-6}$ (Default). Used for gradient-based filtering [S1, unofficial].
- `kernel_size` (Cleaning): $3$ then $7$ [S1, unofficial].
- `radius` (Cleaning): $1$ then $3$ [S1, unofficial].
- `size_multiplier`: $200$ (Used in scaling calculation) [S2, unofficial].

### Edge Cases and Pitfalls
- **Gradient Threshold Precision**: The fixed gradient threshold of $3.0 \times 10^{-6}$ may be too aggressive or too lenient depending on the data scale, potentially removing valid structures or keeping noise [S1, unofficial].
- **Empty Grids**: If no voxels survive thresholding, the function returns empty lists to avoid rendering errors [G].
- **Scale Calculation**: The method requires `scales` to compute point sizes via `mean(scales) * 200`; omitting it requires a fallback implementation [S2, unofficial].
- **Color Mapping**: The sources mention RGB extraction but do not specify how scalar grids are converted to RGB; implementers must define a colormap or assume the input grid is already RGB [G].

## Subtopics

### [Density Range Windowing](1571-density-range-windowing.md)
Density Range Windowing restricts rendering to voxels whose scalar density values fall within a specified $[d_{min}, d_{max}]$ interval, allowing for the selective visualization of internal structures by filtering out irrelevant background or occluding tissues. Unlike the global threshold in the parent method, this allows for the isolation of specific density ranges. It is chosen when the user needs to inspect specific tissue types or materials within a heterogeneous volume.

### [Glyph Lines](8934-glyph-lines.md)
Glyph Lines visualizes a 3D vector field by sampling it on a 2D grid at a fixed coordinate and rendering each vector as a line segment centered at the sample point, scaled by magnitude and colored by magnitude. It builds on [Grid Visualization with Thresholding](1515-grid-visualization-with-thresholding.md) by replacing the 3D scatter plot of grid cells with directed line glyphs that explicitly encode vector direction and magnitude, rather than just scalar presence. Unlike [Density Range Windowing](1571-density-range-windowing.md) which focuses on scalar opacity, this method is specialized for vector field topology and flow visualization.

### Real-time Volumetric Scatter Plot Visualization
A method to visualize real-time barometer data as a 3D scatter plot on an 8x8x8 volumetric LED cube, allowing tilt-based viewing angle adjustment [S3, unofficial]. It queries a Thingspeak channel via HTTP GET request every 2 minutes, parses JSON data, and draws voxels [S3, unofficial]. The Particle's accelerometer detects cube tilt to shift the position of each plot voxel, enabling multi-angle viewing [S3, unofficial]. This variant is optimized for hardware-constrained, real-time embedded displays rather than standard software renderers [S3, unofficial].

## Operating characteristics

- **Time Complexity**: Dominated by grid traversal ($O(D \cdot H \cdot W)$) for filtering and extraction. Sorting takes $O(N \log N)$ where $N$ is the number of active voxels [G].
- **Memory Complexity**: $O(D \cdot H \cdot W)$ for the input grid and intermediate masks. Output size is $O(N)$ [G].
- **Measured Performance**: Not given in the sources [G]. Performance depends heavily on the sparsity of the data after thresholding [G].
- **Scaling**: Scales linearly with grid resolution. For very large grids, memory may become a bottleneck if not processed in chunks [G].
- **Strengths**: Simple to implement; fast for sparse data; interactive rotation allows intuitive exploration of 3D structure [S1, S3, unofficial].
- **Limitations**: Does not provide accurate volume rendering (no ray marching, no transparency blending); point-based representation can obscure internal structures; gradient threshold is hardcoded in some implementations [S1, unofficial].
- **When to Use**: Quick inspection, noise removal, and educational visualization where interactive rotation and tilt are prioritized over photorealistic rendering [S1, S3, unofficial].
- **When Not to Use**: Photorealistic rendering, dense volume visualization, or when accurate density integration is required [S1, unofficial].

## Background

The method originated from implementations in the Plenoxels project, which visualized 3D Gaussian splats or grid cells as scatter plots for debugging and inspection [S1, unofficial]. It was further adapted in GaussianScan-Recon for visualizing 3D Gaussian points using Matplotlib, introducing opacity-based sorting and scaling [S2, unofficial]. Additionally, it has been applied in creative coding contexts for real-time volumetric displays on LED cubes, demonstrating its utility in non-traditional rendering hardware [S3, unofficial].

## Sources

[S1] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S2] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S3] Volumetric display and data visualization: 4 animations for the L3DCube, http://digitaljunky.io/volumetric-display-and-data-visualization-4-animations-for-the-l3dcube/, fetched 2026-10-26 (unofficial)
