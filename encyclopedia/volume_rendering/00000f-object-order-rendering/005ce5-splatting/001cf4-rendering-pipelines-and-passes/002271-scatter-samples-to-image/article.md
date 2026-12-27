# Scatter Samples to Image

Also called: Sample Scattering to Image, ScatterSamplesToImage

## Overview
Scatter Samples to Image is a post-processing step that maps computed sample values from arbitrary screen-space positions into a regular 2D image grid [S1, unofficial]. It aggregates non-uniformly distributed data points into a rasterized texture for visualization or further processing [G]. Unlike [Plug-and-Play Ray Marching and Rendering](981-plug-and-play-ray-marching-and-rendering.md) which integrates along rays, this method directly scatters discrete values to pixel coordinates, serving as the final accumulation stage in splatting or point-based rendering pipelines [G].

## How it works
The method takes a set of 2D coordinates and associated multi-channel values, then writes these values into an output image buffer at the corresponding integer pixel locations [S1, unofficial]. It handles boundary conditions by discarding out-of-bounds samples and preserves existing pixel data for locations that receive no samples [S1, unofficial].

**Inputs:**
1.  `sample_positions`: A tensor of shape $(2, N)$, where $N$ is the number of samples. The first row contains $x$ coordinates and the second row contains $y$ coordinates [S1, unofficial].
2.  `samples`: A tensor of shape $(C, N)$, where $C$ is the number of channels. The $k$-th column contains the values for the $k$-th sample [S1, unofficial].
3.  `image_shape`: A tuple $(H, W)$ defining the height and width of the output image [G].
4.  `default_values`: (Optional) A vector of length $C$ providing default values for channels. In standard implementations, pixels with no samples are left untouched; this parameter is specific to interfaces like PyTorch's `ScatterSamplesToImage` [S1, unofficial].

**Outputs:**
1.  `image_out`: A tensor of shape $(C, H, W)$ containing the scattered values [S1, unofficial].
2.  `sample_mask_out`: A tensor of shape $(1, H, W)$, where each element is $1$ if at least one sample was written to that pixel, and $0$ otherwise [S1, unofficial].

**Data Structures:**
*   The output image is stored in channel-first format $(C, H, W)$ [S1, unofficial].
*   The mask is a single-channel float or integer tensor [S1, unofficial].

**Algorithm:**
1.  Initialize `image_out` with existing data or zeros. If `default_values` are provided, they initialize empty pixels; otherwise, pixels with no samples remain untouched from their initial state [S1, unofficial].
2.  Initialize `sample_mask_out` with zeros.
3.  For each sample index $k$ from $0$ to $N-1$:
    a.  Retrieve position $(x_k, y_k)$ from `sample_positions`.
    b.  Retrieve values $\mathbf{v}_k$ from `samples`.
    c.  Convert floating-point coordinates to integer pixel indices:
        $$ i = \lfloor x_k \rfloor, \quad j = \lfloor y_k \rfloor $$
        *Note: The exact rounding method depends on the coordinate system definition. Standard scatter operations typically use floor or direct casting [G].*
    d.  Check boundary conditions:
        If $0 \le i < W$ and $0 \le j < H$:
        i.  Write $\mathbf{v}_k$ to `image_out` at channel $c$, row $j$, column $i$ for all $c \in [0, C-1]$.
        ii. Set `sample_mask_out` at row $j$, column $i$ to $1$.
        Else:
        Ignore the sample [S1, unofficial].

**Parameters:**
*   `default_values`: A vector of doubles providing default values for the 8 channels, used in the PyTorch interface `ScatterSamplesToImage` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds:** Samples with coordinates outside $[0, W)$ or $[0, H)$ are discarded [S1, unofficial].
*   **Empty Pixels:** Pixels receiving no samples are not overwritten unless `default_values` are explicitly provided [S1, unofficial]. This can lead to uninitialized memory artifacts if the output buffer is not pre-zeroed [G].
*   **Collision:** If multiple samples map to the same pixel, the result depends on the implementation (overwrite vs. atomic add). The source does not specify accumulation, so simple scattering (last-write-wins or atomic add) is assumed [G].
*   **Precision:** Floating-point to integer conversion must be handled consistently (e.g., floor vs. round) to avoid off-by-one errors [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scatter_samples_to_image(sample_positions, samples, image_shape, default_values=None):
    """
    Scatters sample values to an image grid.
    
    Args:
        sample_positions: Sequence of (x, y) coordinates, length N.
        samples: Sequence of channel values per sample, shape (C, N).
        image_shape: Tuple (H, W).
        default_values: Optional sequence of length C.
        
    Returns:
        image_out: List of lists of lists, shape (C, H, W).
        sample_mask_out: List of lists, shape (H, W).
    """
    C = len(samples)
    N = len(samples[0])
    H, W = image_shape
    
    # Initialize output buffers
    if default_values is not None:
        image_out = [[[default_values[c] for _ in range(W)] for _ in range(H)] for _ in range(C)]
    else:
        image_out = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(C)]
        
    sample_mask_out = [[0 for _ in range(W)] for _ in range(H)]
    
    for k in range(N):
        x_k = sample_positions[0][k]
        y_k = sample_positions[1][k]
        v_k = [samples[c][k] for c in range(C)]
        
        i = math.floor(x_k)
        j = math.floor(y_k)
        
        if 0 <= i < W and 0 <= j < H:
            for c in range(C):
                image_out[c][j][i] = v_k[c]
            sample_mask_out[j][i] = 1
            
    return image_out, sample_mask_out
```

## Subtopics

### [Surface Rendering with Scatter Accumulation](18797-surface-rendering-with-scatter-accumulation.md)
This method is a rendering pass that queries surface properties (albedo, BRDF, normals) at hit points and scatters them into per-ray maps using a scatter operation, handling optional noise jittering and relighting outputs. It operates on discrete surface intersections to extract material properties and visibility masks for downstream relighting or metric evaluation.

### 2D Trace Heatmap Rendering
Initialize canvas dimensions: width is `traceCount * 2`, height is `sampleCount` [S2, unofficial]. Compute min and max values across all samples in the 2D array `samples[traceCount][sampleCount]` [S2, unofficial]. Calculate range as `max - min`, defaulting to 1 if range is 0 to avoid division by zero [S2, unofficial]. Render grayscale heatmap: for each pixel at $(i, j)$, calculate normalized value $v = (samples[i][j] - \text{min}) / \text{range}$, compute color intensity $\text{color} = \lfloor v \times 255 \rfloor$, and set RGBA values to $(\text{color}, \text{color}, \text{color}, 255)$ in the image data buffer [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of samples. Each sample is processed once [G].
*   **Memory Complexity:** $O(C \cdot H \cdot W)$ for the output image and mask [G].
*   **Performance:** Highly parallelizable on GPU. The main bottleneck is memory bandwidth when writing to the image buffer, especially with many samples colliding on the same pixel (atomic contention) [G].
*   **Strengths:** Simple implementation, efficient for sparse data, hardware-accelerated via scatter operations [G].
*   **Limitations:** No inherent anti-aliasing or filtering; sharp artifacts may appear if samples are sparse. Collision handling (overwrite vs. add) must be chosen carefully [G].
*   **When to use:** When you have a set of discrete points (e.g., from ray marching, particle systems, or splatting) and need to visualize them as a 2D image [G].
*   **When not to use:** When smooth interpolation or filtering is required (use splatting with kernels instead) [G].

## Background
The concept of scattering samples to an image grid is a fundamental operation in computer graphics, particularly in post-processing and visualization pipelines [G]. The specific implementation details described here are derived from unofficial sources related to adaptive sampling and visualization tools [S1, unofficial].

## Sources
[S1] Learning adaptive sampling and reconstruction for Volume Visualization, https://github.com/shamanDevel/AdaptiveSampling, fetched 2026-10-27 (unofficial)
[S2] https://github.com/rubensrudio/SeismicDataCompressor, https://github.com/rubensrudio/SeismicDataCompressor, fetched 2026-10-28 (unofficial)
