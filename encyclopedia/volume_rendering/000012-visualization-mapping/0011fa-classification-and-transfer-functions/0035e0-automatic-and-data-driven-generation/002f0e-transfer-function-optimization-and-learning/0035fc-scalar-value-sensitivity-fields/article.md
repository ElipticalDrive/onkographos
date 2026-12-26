# Scalar Value Sensitivity Fields


## Overview
Scalar Value Sensitivity Fields are visualization techniques that map the sensitivity of a rendered volume image to modifications in the opacity transfer function domain, conditioned on specific scalar values [S1]. They solve the problem of understanding how local edits to a transfer function impact specific spatial regions of the volume, allowing users to predict which parts of the image will change before applying an edit [S1]. Unlike Region Sensitivity Plots, which show transfer function sensitivity conditioned on image regions, this method shows image sensitivity conditioned on transfer function scalar values [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A rendered volume image, an opacity transfer function, a grid resolution parameter $r$, and a selected scalar value index or range from the transfer function domain [S1].
*   **Output:** A 3-tensor $\Sigma \in \mathbb{R}^{256 \times r \times r}$, where each slice $\Sigma(i, \cdot, \cdot)$ is an $r \times r$ field representing the sensitivity of image blocks to changes in the opacity transfer function at scalar value index $i$ [S1].

**Data Structures:**
*   **Sensitivity Tensor ($\Sigma$):** A 3-dimensional array where the first dimension corresponds to the 256 discrete scalar values of the opacity transfer function, and the second and third dimensions correspond to the spatial grid of the image divided into $r \times r$ blocks [S1].
*   **Image Blocks:** The output image is partitioned into a grid of $r \times r$ non-overlapping blocks, where each block aggregates the sensitivity of all pixels within it [S1].

**Method Steps:**
1.  **Grid Definition:** Define a grid resolution $r$ and divide the rendered image into $r \times r$ blocks [S1].
2.  **Sensitivity Computation:** For each scalar value index $i \in [0, 255]$ and each block in the $r \times r$ grid, compute the transfer function sensitivity using Equation 11 from the source [S1].
3.  **Tensor Assembly:** Construct the 3-tensor $\Sigma$ where $\Sigma(i, \cdot, \cdot)$ stores the sensitivity values for scalar value $i$ across all image blocks [S1].
4.  **Acceleration:** Perform the backpropagation required to compute these sensitivities in parallel on a GPU using minibatches of size 64 [S1].
5.  **Visualization (Filtering):** To visualize the impact of a user-selected region in the transfer function domain, apply a Gaussian filter to the sequence of fields in $\Sigma$ centered at the selected scalar value with a specified bandwidth [S1]. The filter weights are superimposed on the sensitivity plot in red [S1].
6.  **Visualization (Color Mapping):** Color-map the sensitivity values based on the global range of the field [S1]. Encode the range specific to the user's selection via opacity mapping to highlight high-sensitivity areas [S1].

**Formulas:**
*   **Sensitivity Definition:** The sensitivity for a block is computed using Equation 11 from [S1].
*   **Tensor Layout:** $\Sigma \in \mathbb{R}^{256 \times r \times r}$ [S1].

**Parameters:**
*   **Grid Resolution ($r$):** Typically set to 8 or 16 to balance latency and detail [S1]. Setting $r=256$ (pixel-level sensitivity) is prohibitively costly [S1].
*   **Minibatch Size:** 64 for GPU parallelization [S1].
*   **Gaussian Bandwidth:** A user-defined parameter for filtering the sensitivity fields centered at the selected scalar value [S1].

**Edge Cases and Pitfalls:**
*   **Computational Cost:** Computing sensitivity at pixel-level resolution ($r=256$) requires $256^2$ backpropagation passes, which is too slow for interactive use [S1].
*   **Global vs. Local Context:** The sensitivity field for a specific edit is small relative to the global sensitivity, so the range specific to the user's selection is encoded via opacity mapping to highlight high-sensitivity areas [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_scalar_value_sensitivity_fields(rendered_image, opacity_tf, grid_resolution=16):
    """
    Computes the Scalar Value Sensitivity Field tensor.
    
    Args:
        rendered_image: The current volume rendered image (2D list of floats).
        opacity_tf: The opacity transfer function array (size 256).
        grid_resolution: The resolution r of the output sensitivity grid blocks.
        
    Returns:
        sigma: A 3-tensor of shape (256, r, r).
    """
    r = grid_resolution
    h = len(rendered_image)
    w = len(rendered_image[0])
    block_h = h // r
    block_w = w // r
    
    # Initialize 3-tensor Sigma with zeros
    sigma = [[[0.0] * r for _ in range(r)] for _ in range(256)]
    
    # Compute sensitivity for each scalar value index i
    # Accelerate with GPU backpropagation in minibatches of 64
    for i in range(256):
        # Compute sensitivity map for scalar value i using backpropagation through the renderer
        sensitivity_map = compute_sensitivity_map(rendered_image, opacity_tf, i)
        
        # Aggregate sensitivity into r x r blocks
        for row in range(r):
            for col in range(r):
                y_start = row * block_h
                y_end = y_start + block_h
                x_start = col * block_w
                x_end = x_start + block_w
                
                # Extract block values
                block_values = []
                for y in range(y_start, y_end):
                    for x in range(x_start, x_end):
                        block_values.append(sensitivity_map[y][x])
                
                # Aggregate via mean
                sigma[i][row][col] = sum(block_values) / len(block_values)
                
    return sigma

def compute_sensitivity_map(rendered_image, opacity_tf, index):
    """
    Simulates backpropagation to compute the gradient of the rendered image 
    with respect to the opacity transfer function value at the given index.
    """
    h = len(rendered_image)
    w = len(rendered_image[0])
    # In practice, this uses automatic differentiation through the rendering pipeline
    return [[0.0] * w for _ in range(h)]

def apply_gaussian_filter(sigma, selected_scalar_value, bandwidth=1.0):
    """
    Applies a Gaussian filter to the sequence of fields centered at a selected scalar value.
    """
    start_idx = max(0, selected_scalar_value - int(bandwidth * 2))
    end_idx = min(256, selected_scalar_value + int(bandwidth * 2) + 1)
    indices = list(range(start_idx, end_idx))
    
    # Compute Gaussian weights
    weights = [math.exp(-0.5 * ((idx - selected_scalar_value) / bandwidth) ** 2) for idx in indices]
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]
    
    h = len(sigma[0])
    w = len(sigma[0][0])
    aggregated = [[0.0] * w for _ in range(h)]
    
    # Superimpose filter weights on the sensitivity plot
    for k, idx in enumerate(indices):
        for row in range(h):
            for col in range(w):
                aggregated[row][col] += weights[k] * sigma[idx][row][col]
                
    return aggregated
```

## Operating characteristics
*   **Time Complexity:** The computation requires backpropagation for each of the 256 scalar values. With a grid resolution $r$, the spatial aggregation is $O(256 \cdot r^2)$ [S1]. The dominant cost is the backpropagation, which is accelerated via GPU parallelization in minibatches of 64 [S1].
*   **Memory Complexity:** The output is a 3-tensor of size $256 \times r \times r$ [S1]. For $r=16$, this is $256 \times 256 = 65,536$ values, which is negligible [S1].
*   **Performance:** Setting $r=256$ is prohibitively costly [S1]. $r=8$ or $16$ provides a good balance between latency and detail [S1].
*   **Strengths:** Provides immediate visual feedback on where in the volume an edit to the transfer function will have an impact [S1]. Complements Region Sensitivity Plots by offering the inverse perspective (transfer function to image versus image to transfer function) [S1].
*   **Limitations:** The sensitivity is relative to the global sensitivity, which may obscure local changes if not encoded properly via opacity mapping [S1].

## Background
Scalar Value Sensitivity Fields were introduced in the context of a generative model for volume rendering, specifically within the opacity transfer function latent space exploration [S1]. The method is part of a broader interface that combines Region Sensitivity Plots and Scalar Value Sensitivity Fields to help users understand the relationship between transfer function edits and rendered image changes [S1]. It was demonstrated on the Foot dataset to show how sensitivity fields can identify specific anatomical structures, such as bone density [S1].

## Sources
[S1] A Generative Model for Volume Rendering, https://doi.org/10.1109/tvcg.2018.2816059, fetched 2026-10-26
