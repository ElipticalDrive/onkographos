# Depth and Image Gradient Regularization

Also called: Curvature Regularization with Gradient Masking, Depth Regularization with Image Gradient Weighting

## Overview
Depth and Image Gradient Regularization defines a loss term $\mathcal{L}_{\text{reg. depth}}$ that weights second-order depth derivatives by exponential image gradient magnitudes [S1]. It builds on [Second Derivative Computation](6353-second-derivative-computation.md) [G].

## How it works
The method operates on a 2D grid of predicted depth values $D$ and a corresponding 2D grid of RGB image intensities $\mathbf{I}$ [S1]. The output is a scalar regularization loss value $\mathcal{L}_{\text{reg. depth}}$ computed per pixel or summed over the image [S1].

### Data Structures
*   **Depth Grid:** 2D array of floats [S1].
*   **Image Grid:** 3D array of floats [S1].
*   **Boundary Handling:** The finite difference stencils require neighbors outside the active domain [G]. The source does not specify the padding strategy (e.g., zero, replicate, clamp) [S1]. Zero-padding is the standard assumption for discrete grid derivatives [G].

### Steps and Formulas
The computation proceeds in three stages: horizontal and vertical second-order depth derivatives, horizontal and vertical image gradient magnitudes, and finally the weighted loss combination [S1].

1.  **Compute Horizontal Second-Order Depth Derivative ($D_x^{\Delta}$):**
    $$D_x^{\Delta}[\mathbf{u}] = D[\mathbf{u}_{x-1}, \mathbf{u}_y] - 2D[\mathbf{u}_x, \mathbf{u}_y] + D[\mathbf{u}_{x+1}, \mathbf{u}_y]$$
    This approximates the second partial derivative using a central difference stencil [S1].

2.  **Compute Vertical Second-Order Depth Derivative ($D_y^{\Delta}$):**
    $$D_y^{\Delta}[\mathbf{u}] = D[\mathbf{u}_x, \mathbf{u}_{y-1}] - 2D[\mathbf{u}_x, \mathbf{u}_y] + D[\mathbf{u}_x, \mathbf{u}_{y+1}]$$

3.  **Compute Horizontal Image Gradient Magnitude ($\mathbf{I}_x^{\Delta}$):**
    $$\mathbf{I}_x^{\Delta}[\mathbf{u}] = \max\left(|\mathbf{I}[\mathbf{u}_{x-1}, \mathbf{u}_y] - \mathbf{I}[\mathbf{u}_x, \mathbf{u}_y]|, |\mathbf{I}[\mathbf{u}_{x+1}, \mathbf{u}_y] - \mathbf{I}[\mathbf{u}_x, \mathbf{u}_y]|\right)$$
    This uses the $L_\infty$ norm (maximum absolute difference) over the horizontal neighbors to estimate the gradient magnitude [S1].

4.  **Compute Vertical Image Gradient Magnitude ($\mathbf{I}_y^{\Delta}$):**
    $$\mathbf{I}_y^{\Delta}[\mathbf{u}] = \max\left(|\mathbf{I}[\mathbf{u}_x, \mathbf{u}_{y-1}] - \mathbf{I}[\mathbf{u}_x, \mathbf{u}_y]|, |\mathbf{I}[\mathbf{u}_x, \mathbf{u}_{y+1}] - \mathbf{I}[\mathbf{u}_x, \mathbf{u}_y]|\right)$$
    This uses the $L_\infty$ norm over the vertical neighbors [S1].

5.  **Compute Regularization Loss:**
    $$\mathcal{L}_{\text{reg. depth}}[\mathbf{u}] = D_x^{\Delta}[\mathbf{u}] \exp\left(8 \cdot \mathbf{I}_x^{\Delta}[\mathbf{u}]\right) + D_y^{\Delta}[\mathbf{u}] \exp\left(8 \cdot \mathbf{I}_y^{\Delta}[\mathbf{u}]\right)$$
    The total loss is the sum of the depth curvatures weighted by an exponential function of the image gradient magnitude [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def depth_image_gradient_regularization(depth_map, image_map):
    """
    Computes the depth and image gradient regularization loss.
    
    Args:
        depth_map: 2D numpy array of shape (H, W), float32.
        image_map: 3D numpy array of shape (H, W, C), float32.
        
    Returns:
        scalar loss value.
    """
    H, W = depth_map.shape
    total_loss = 0.0
    
    for y in range(H):
        for x in range(W):
            # Boundary handling: zero-padding for out-of-bounds indices [G]
            def get_depth(dx, dy):
                nx, ny = x + dx, y + dy
                return depth_map[ny, nx] if 0 <= ny < H and 0 <= nx < W else 0.0
            def get_image(dx, dy):
                nx, ny = x + dx, y + dy
                return image_map[ny, nx] if 0 <= ny < H and 0 <= nx < W else 0.0

            # 1. Second-order depth derivatives
            d_center = depth_map[y, x]
            D_x_delta = get_depth(-1, 0) - 2.0 * d_center + get_depth(1, 0)
            D_y_delta = get_depth(0, -1) - 2.0 * d_center + get_depth(0, 1)

            # 2. Image gradient magnitudes (L-infinity norm)
            i_center = get_image(0, 0)
            I_x_delta = max(abs(get_image(-1, 0) - i_center), abs(get_image(1, 0) - i_center))
            I_y_delta = max(abs(get_image(0, -1) - i_center), abs(get_image(0, 1) - i_center))

            # 3. Weighted loss
            total_loss += D_x_delta * math.exp(8.0 * I_x_delta) + D_y_delta * math.exp(8.0 * I_y_delta)
            
    return total_loss
```

### Parameters
*   **Gradient Weight Scale:** The constant $8$ is a hyperparameter scaling the gradient influence in the exponential term [S1].

### Edge Cases and Pitfalls
*   **Boundary Conditions:** The stencil requires neighbors at $x-1, x+1, y-1, y+1$ [G]. Pixels on the image border lack one or more neighbors [G].
*   **Numerical Stability:** The exponential function $\exp(8 \cdot \mathbf{I}^{\Delta})$ can overflow if image gradients are large [G].
*   **Sign of Curvature:** The formula uses the raw second derivative $D_x^{\Delta}$, which can be positive or negative, rather than an absolute value [S1].

## Subtopics

### Auxiliary Gradient Constraint
A penalty term using hyperparameter $\alpha$ to constrain the shape of an auxiliary gradient [S2, unofficial]. When $\alpha \le 1$, the auxiliary gradient is active in a narrower range than the distance field [S2, unofficial]. As $\alpha$ increases, the shape becomes more concentrated near the cusps [S2, unofficial]. This constraint leads to a unique set of auxiliary gradients [S2, unofficial]. The auxiliary gradient is strongly activated near the cusp of the distance field where distances from several objects are similar, unlike the distance field which is smoother [S2, unofficial]. Without auxiliary gradients, incorrect volume densities occur in empty regions [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(H \cdot W)$ per image, as it requires a constant number of operations per pixel for the finite differences and exponential weighting [G].
*   **Memory Complexity:** $O(H \cdot W)$ to store intermediate gradient and derivative maps if computed explicitly, or $O(1)$ if computed on-the-fly during a single pass [G].

## Background
The method was introduced in the context of "PixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction" [S1]. The auxiliary gradient constraint variant is described in "Neural Density-Distance Fields" [S2, unofficial].

## Sources
[S1] PixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01840, fetched 2026-10-26
[S2] Neural Density-Distance Fields, https://doi.org/10.48550/arXiv.2207.14455, fetched 2026-10-27 (unofficial)
