# Differentiable Blending Point Renderer

Also called: Differentiable Point Rasterizer with Blending, Differentiable Point-based Rasterizer with Blending

## Overview
The Differentiable Blending Point Renderer is a point-based rasterization method that replaces fuzzy depth-testing with front-to-back alpha blending to enable the direct optimization of point opacities via backpropagation [S1]. It allows the system to automatically identify and remove redundant or outlier points by driving their alpha values toward zero, serving as the core rendering engine for the Visual Error Tomography (VET) pipeline [S1]. Unlike sibling methods that rely on fixed depth tests or non-differentiable sorting, this approach maintains differentiability through a sigmoid parameterization of opacity, facilitating joint optimization of geometry and appearance [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of points, each defined by a 3D position, a feature vector (encoding color and potentially other attributes), and a raw opacity parameter $\alpha_{raw}$ [S1].
*   Camera parameters (view and projection matrices) [S1].
*   Reference images for loss computation [S1].

**Outputs:**
*   Rendered color images $C_{u,v}$ [S1].
*   Gradients with respect to point positions, feature vectors, and raw opacities $\alpha_{raw}$ [S1].

### Data Structures
*   **Point Cloud:** A collection of points where each point stores a 3D position $(x, y, z)$, a feature vector encoding color $c_m$, and a raw opacity scalar $\alpha_{raw} \in (-\infty, \infty)$ [S1].
*   **Per-Pixel Linked Lists:** For each pixel $(u, v)$, a list of indices pointing to points projected onto that pixel [S1].
*   **Sorted Lists:** The per-pixel lists sorted by depth (distance from camera) [S1].

### Parameters
*   **Sigmoid Scaling:** The opacity transformation uses a scaling factor derived from the source formula $\alpha = \text{sigmoid}((10 + f \cdot t) \cdot \alpha_{raw})$ [S1].
    *   $f$: A scaling constant [S1].
    *   $t$: A time or epoch-dependent factor [S1].
    *   The sources state alpha is stored in $(-\infty, \infty)$ and converted to $[0, 1]$ using sigmoid for differentiability [S1].
*   **Transparency Threshold:** Points with high transparency (low opacity) are considered outliers and removed [S1]. The exact threshold value is not specified in the sources [S1].

### Formulas
The final color $C_{u,v}$ for a pixel is computed using front-to-back alpha blending [S1]:

$$
C_{u,v} = \sum_{m=1}^{|\lambda|} T_m \cdot \alpha_m \cdot c_m
$$

Where:
*   $\lambda$ is the sorted per-pixel linked list of points [S1].
*   $m$ is the index in the sorted list, from $1$ to $|\lambda|$ [S1].
*   $\alpha_m$ is the alpha value of point $m$, computed as $\alpha_m = \text{sigmoid}((10 + f \cdot t) \cdot \alpha_{raw, m})$ [S1].
*   $c_m$ is the color of point $m$ [S1].
*   $T_m$ is the transmission variable, representing the amount of light passing through all previous points in the list:
    $$
    T_m = \prod_{i=1}^{m-1} (1 - \alpha_i)
    $$
    With $T_1 = 1$ [S1].

### Steps
1.  **Initialization:** Initialize the point cloud with positions, opacities (as raw values $\alpha_{raw}$), and feature vectors [S1].
2.  **Projection:** Project all 3D points to 2D screen space to determine which pixels they affect [S1].
3.  **Collection:** Render points to per-pixel linked lists using a custom CUDA per-pixel counting and collection pass [S1].
4.  **Sorting:** Sort the points in each per-pixel linked list by depth (front-to-back) using fast GPU bitonic sorting [S1].
5.  **Opacity Parameterization:** Store opacities as raw values $\alpha_{raw} \in (-\infty, \infty)$ [S1].
6.  **Blending:** For each pixel, iterate through the sorted list, compute $\alpha_m$ from $\alpha_{raw, m}$ using the sigmoid function, compute $T_m$, and accumulate the color contribution $T_m \cdot \alpha_m \cdot c_m$ [S1].
7.  **Loss Computation:** Compute the loss between the rendered image and the reference image [S1].
8.  **Backpropagation:** Backpropagate the loss to optimize point descriptors, positions, and raw opacities $\alpha_{raw}$ [S1].
9.  **Pruning (Post-Optimization):** During or after optimization, points that receive high transparency (low $\alpha_m$) are identified as outliers and removed from the point cloud [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    """Standard sigmoid function."""
    return 1.0 / (1.0 + math.exp(-x))

def project_point(pos, cam_params):
    """Standard perspective projection to screen coordinates [G]."""
    # Simplified projection for demonstration; production uses CUDA kernel [S1]
    u = int((pos[0] * cam_params['fx'] / pos[2]) + cam_params['cx'])
    v = int((pos[1] * cam_params['fy'] / pos[2]) + cam_params['cy'])
    return u, v

def render_points(points, resolution, cam_params):
    """
    Renders points using differentiable front-to-back alpha blending.
    
    Args:
        points: List of point dicts with keys: 'pos', 'color', 'alpha_raw'
        resolution: (width, height)
        cam_params: Camera intrinsic parameters
    Returns:
        image: 2D list of RGB tuples
    """
    width, height = resolution
    # Initialize per-pixel lists
    pixel_lists = { (u, v): [] for u in range(width) for v in range(height) }
    
    # Step 1: Project and collect points into per-pixel lists [S1]
    for p in points:
        u, v = project_point(p['pos'], cam_params)
        if 0 <= u < width and 0 <= v < height:
            pixel_lists[(u, v)].append(p)
            
    # Step 2: Sort each list by depth (front-to-back) [S1]
    sorted_lists = {}
    for key, plist in pixel_lists.items():
        # Sort by Z-coordinate as a proxy for depth [G]
        sorted_lists[key] = sorted(plist, key=lambda p: p['pos'][2])
        
    # Step 3: Blend colors front-to-back [S1]
    image = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    scale_factor = 10.0 # Represents (10 + f * t) from source [S1]
    
    for u in range(width):
        for v in range(height):
            current_transmission = 1.0
            pixel_color = [0.0, 0.0, 0.0]
            for p in sorted_lists[(u, v)]:
                # Convert raw opacity to [0, 1] using sigmoid [S1]
                alpha = sigmoid(scale_factor * p['alpha_raw'])
                color = p['color']
                # Contribution: T_m * alpha_m * c_m
                contribution = [current_transmission * alpha * c for c in color]
                pixel_color = [pixel_color[i] + contribution[i] for i in range(3)]
                # Update transmission for next point: T_{m+1} = T_m * (1 - alpha_m)
                current_transmission *= (1.0 - alpha)
            image[v][u] = tuple(pixel_color)
    return image

def prune_points(points, threshold=0.01):
    """
    Removes points with opacity below a threshold.
    Points with high transparency (low opacity) are considered outliers [S1].
    """
    surviving_points = []
    scale_factor = 10.0 # Represents (10 + f * t) from source [S1]
    for p in points:
        alpha = sigmoid(scale_factor * p['alpha_raw'])
        if alpha > threshold:
            surviving_points.append(p)
    return surviving_points
```

### Edge Cases and Pitfalls
*   **Precision:** Alpha is stored in $(-\infty, \infty)$ and converted to $[0, 1]$ using the sigmoid function for differentiability [S1].
*   **Multi-resolution:** The rendering is performed four times with progressively lower resolutions, and these are fed into a multi-scalar U-Net with gated convolutions followed by a neural camera sensor module [S1].
*   **Backward Pass Storage:** For the backwards pass, only the sorted per-pixel lists have to be stored [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** The rendering involves per-pixel sorting, which is optimized with GPU bitonic sorting [S1]. The multi-resolution rendering adds overhead [S1].
*   **Memory:** Requires storing per-pixel linked lists and sorted lists, with the backward pass requiring storage of the sorted per-pixel lists [S1].

### Measured Performance
*   Not given in the sources.

### Scaling
*   The method uses a multi-resolution approach (four resolutions) and a U-Net, which may scale differently than single-resolution renderers [S1].

### Strengths and Limitations
*   **Strengths:** Enables automatic optimization of point opacities, allowing for effective outlier removal and point cloud cleaning without manual topological operations [S1]. Integrates well with Visual Error Tomography for point spawning [S1].
*   **Limitations:** Requires custom CUDA implementations for efficient per-pixel counting, collection, and sorting [S1]. The exact parameters for opacity scaling are not fully detailed in the sources [S1].

### When to Use
*   Use when the goal is to optimize a point cloud for rendering quality while simultaneously cleaning it of outliers, particularly in the context of the VET pipeline [S1].

## Background

### Origin
*   The method is based on the work of Rückert et al. [2022] and was introduced by Linus Franke, Darius Rückert, Laura Fink, Matthias Innmann, and Marc Stamminger in the paper "VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering" published at Siggraph Asia 2023 [S1].

### History and Development
*   The approach was developed to address deficiencies in point clouds obtained from structure-from-motion, such as outliers and missing geometry [S1]. It combines differentiable rendering with Visual Error Tomography to iteratively clean and spawn points [S1].

### Usage
*   Used as the core rendering and optimization engine in the VET pipeline to clean initial point clouds and refine geometry during training [S1].

## Sources

[S1] VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering, https://doi.org/10.1145/3610548.3618212, fetched 2026-10-26
