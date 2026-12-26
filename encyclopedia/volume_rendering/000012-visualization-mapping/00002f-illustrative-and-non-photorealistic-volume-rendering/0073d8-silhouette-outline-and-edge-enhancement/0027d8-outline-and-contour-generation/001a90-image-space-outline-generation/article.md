# Image Space Outline Generation

Also called: Edge extraction from depth/normal maps, Hertzmann's outline generation, Outline Post Processing

## Overview
Image Space Outline Generation is a post-processing technique that renders non-photorealistic outlines by extracting edges from rendered depth or normal maps [S2, unofficial][S1, unofficial]. It solves the problem of defining object boundaries by leveraging the observation that depth differences are minimal between adjacent pixels of a single object and large between objects, while surface normals vary smoothly across a single surface but show discontinuities between surfaces [S1, unofficial]. The method relies on the depth buffer for its simplicity over more complex analytical approaches [S2, unofficial].

## How it works
**Inputs:**
*   Depth buffer (Z-buffer) containing the depth value for each pixel [S1, unofficial].
*   Normal buffer (optional) containing the surface normal vector for each pixel [S1, unofficial].

**Outputs:**
*   Binary edge map indicating outline pixels [S1, unofficial].

**Data Structures:**
*   **Depth Buffer:** A 2D array of floating-point or fixed-point values, one per screen pixel [G].
*   **Normal Buffer:** A 2D array of 3-component vectors (x, y, z), one per screen pixel [G].
*   **Edge Map:** A 2D array of binary flags indicating edge presence [S1, unofficial].

**Steps:**
1.  **Extract Depth Edges:** Apply an edge detection filter (e.g., Sobel filter) to the depth buffer [S1, unofficial]. Pixels with a gradient magnitude exceeding a threshold are marked as depth edges, which reflect C0 discontinuities [S1, unofficial].
2.  **Extract Normal Edges (Optional):** If a normal buffer is available, apply the same edge detection filter to the normal components [S1, unofficial]. Pixels with a high gradient magnitude are marked as normal edges, which reflect C1 discontinuities [S1, unofficial].
3.  **Combine Edges:** Merge the depth edge map and normal edge map [S1, unofficial]. A pixel is considered an outline pixel if it is marked in either map, yielding all perceptually significant silhouettes [S1, unofficial].
4.  **Post-Processing (Optional):** Convert the pixel-based edge map into analytical curves for further processing, such as modifying line qualities [S1, unofficial].

**Formulas:**
*   **Sobel Filter (Depth):** For a pixel at $(x, y)$ with depth $d(x,y)$, the gradient magnitude $G_d$ is:
    $$ G_d = \sqrt{G_x^2 + G_y^2} $$
    where $G_x$ and $G_y$ are the horizontal and vertical gradients computed using Sobel kernels [S1, unofficial][G].
*   **Edge Thresholding:** A pixel is an edge if $G_d > T_d$, where $T_d$ is a depth threshold [G].
*   **Normal Gradient:** Similarly, for normals $\mathbf{n}(x,y)$, compute the gradient magnitude $G_n$ of the normal components. A pixel is a normal edge if $G_n > T_n$ [G].

**Parameters:**
*   **Thresholds ($T_d, T_n$):** Not given in the sources. [S1, unofficial]
*   **Kernel Size:** Sobel kernels are typically $3 \times 3$. [G]

**Edge Cases and Pitfalls:**
*   **Precision:** Depth buffer precision limits the ability to detect small depth differences [G]. Ensure sufficient depth buffer precision to avoid missing thin objects.
*   **Boundary Handling:** Convolution kernels require padding or clamping at image borders to avoid index out-of-bounds errors [G].
*   **Pixel Lists:** Detected edges only exist as lists of pixels, requiring analytical curve calculation for stylization [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_outlines(depth_buffer, normal_buffer=None, depth_threshold=0.0, normal_threshold=0.0):
    """
    Generate outlines from depth and/or normal buffers.
    
    Args:
        depth_buffer: 2D list of depth values.
        normal_buffer: List of 3 2D lists representing x, y, z normal components (optional).
        depth_threshold: Threshold for depth edge detection.
        normal_threshold: Threshold for normal edge detection.
        
    Returns:
        edge_map: 2D list of booleans indicating outline pixels.
    """
    height = len(depth_buffer)
    width = len(depth_buffer[0])
    edge_map = [[False] * width for _ in range(height)]

    # Step 1: Extract Depth Edges
    depth_grad_x = sobel_filter(depth_buffer, axis=1)
    depth_grad_y = sobel_filter(depth_buffer, axis=0)
    depth_gradient_magnitude = [[0.0] * width for _ in range(height)]
    for i in range(height):
        for j in range(width):
            depth_gradient_magnitude[i][j] = (depth_grad_x[i][j]**2 + depth_grad_y[i][j]**2)**0.5

    for i in range(height):
        for j in range(width):
            if depth_gradient_magnitude[i][j] > depth_threshold:
                edge_map[i][j] = True

    # Step 2: Extract Normal Edges (if normal buffer is provided)
    if normal_buffer is not None:
        normal_grad_x = [sobel_filter(normal_buffer[k], axis=1) for k in range(3)]
        normal_grad_y = [sobel_filter(normal_buffer[k], axis=0) for k in range(3)]

        normal_gradient_magnitude = [[0.0] * width for _ in range(height)]
        for i in range(height):
            for j in range(width):
                mag_sq = 0.0
                for k in range(3):
                    mag_sq += normal_grad_x[k][i][j]**2 + normal_grad_y[k][i][j]**2
                normal_gradient_magnitude[i][j] = mag_sq**0.5

        for i in range(height):
            for j in range(width):
                if normal_gradient_magnitude[i][j] > normal_threshold:
                    edge_map[i][j] = True

    return edge_map

def sobel_filter(buffer, axis):
    """
    Apply Sobel filter to a 2D buffer along a specified axis.
    
    Args:
        buffer: 2D list.
        axis: 0 for vertical (y), 1 for horizontal (x).
        
    Returns:
        Gradient magnitude along the specified axis.
    """
    height = len(buffer)
    width = len(buffer[0])
    gradient = [[0.0] * width for _ in range(height)]
    if axis == 0:
        kernel = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                val = 0.0
                for ki in range(3):
                    for kj in range(3):
                        val += buffer[i-1+ki][j-1+kj] * kernel[ki][kj]
                gradient[i][j] = val
    else:
        kernel = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                val = 0.0
                for ki in range(3):
                    for kj in range(3):
                        val += buffer[i-1+ki][j-1+kj] * kernel[ki][kj]
                gradient[i][j] = val
    return gradient
```

## Subtopics

### [Close-Up Image Depth Map Generation](13992-close-up-image-depth-map-generation.md)
A method to generate a Cumulative Gradient Depth Map (CGDM) for close-up images (defined as scenes with no or multiple vanishing points) by leveraging occlusion cues and local edge histograms. It determines spatial relationships by counting edge amounts, where regions with fewer edges are considered farther away.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels, as it involves a single pass over the depth/normal buffers with a fixed-size kernel [G].
*   **Memory Complexity:** $O(N)$ for storing the edge map [G].
*   **Performance:** Generally fast and simple to implement, suitable for real-time applications [S1, unofficial][S2, unofficial].
*   **Strengths:** Simple implementation, works with any rendered scene, fast [S1, unofficial][S2, unofficial].
*   **Limitations:** Pixel-based edges only exist as lists of pixels, requiring analytical curve calculation for stylization [S1, unofficial].
*   **When to use:** When a simple, fast outline effect is needed and high-quality analytical contours are not required [S1, unofficial][S2, unofficial].
*   **When not to use:** When high-quality, smooth, or stylized outlines are needed, or when the scene has significant depth/normal noise [S1, unofficial].

## Background
The method was surveyed by Hertzmann and is often referred to as Hertzmann's outline generation [S1, unofficial]. It relies on the depth buffer for its simplicity over more complex methods [S2, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] lazergenixdev/First-Voxel-Engine, https://github.com/lazergenixdev/First-Voxel-Engine, fetched 2026-10-26 (unofficial)
