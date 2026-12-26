# Non-local Approximated Gradients

Also called: Approximate Gradient, Approximated Spatial Gradients, Loper and Black, OpenDR (Approximated Spatial Gradients), OpenDR Gradients

## Overview
Non-local approximated gradients are a differentiable rendering technique that retains a standard rasterizer in the forward pass and approximates gradients in the backward pass [S2]. Unlike standard approximated gradients that only compute local spatial derivatives, this method incorporates gradients of pixels backpropagated from a loss function to overcome poor local minima and lack of objective awareness [S1, unofficial]. It sets itself apart from sibling methods by using backpropagated loss gradients to guide vertex displacement, rather than relying solely on local geometric smoothness [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A rendered image $I$, a loss function $L(I, I_{\text{target}})$, and scene parameters $\theta$ (e.g., vertex positions $v_i$) [G].
*   **Output:** Gradients $\frac{\partial L}{\partial v_i}$ with respect to the scene parameters [S1, unofficial].

**Data Structures:**
*   **Pixel Representation:** Each pixel $p$ is represented by its color value $c_v$ and its projected position $v_p$ [G]. In the original OpenDR formulation, the pixel position is derived from vertex positions $v_i$ with simplified weights $\tilde{w}_i = 1$ [S1, unofficial]:
    $$ v_p = \frac{\tilde{w}_i v_i}{\tilde{w}_i} $$

**Steps:**
1.  **Forward Pass:** Render the scene using a standard, non-differentiable rasterizer to obtain the image $I$ and pixel positions $v_p$ [S2].
2.  **Loss Computation:** Compute the scalar loss $L$ based on the difference between the rendered image and the target [S1, unofficial].
3.  **Backpropagation of Loss:** Compute the gradient of the loss with respect to the pixel values, $\frac{\partial L}{\partial c_v}$ [S1, unofficial].
4.  **Gradient Mapping via Differential Filters:** Map the pixel-level loss gradients to the parameter space using differential filters (e.g., Sobel filters) [S1, unofficial]. The core approximation assumes that the derivative of the loss with respect to a vertex position can be estimated by the spatial derivatives of the pixel values:
    $$ \left\{ \frac{\partial c_v}{\partial x_p}, \frac{\partial c_v}{\partial y_p} \right\} = \frac{\partial c_v}{\partial v_p} $$
    This formulation allows gradients to flow from pixels adjacent to the boundary, effectively "smearing" the gradient information [S1, unofficial].
5.  **Objective Awareness:** The method incorporates gradients of pixels backpropagated from a loss function into the gradient flow [S1, unofficial]. This ensures that vertex displacements are directed towards minimizing the specific loss (e.g., decreasing intensity if the target is darker) rather than arbitrary geometric changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_non_local_approximated_gradients(vertices, image, target_image, loss_fn):
    # 1. Forward pass is assumed to have produced 'image'
    # 2. Compute loss
    loss = loss_fn(image, target_image)
    # 3. Backpropagate loss to pixel values
    # dL/dc_v is the gradient of loss with respect to each pixel's color
    dL_dc_v = compute_loss_gradient(loss, image, target_image)
    # 4. Apply differential filters to map pixel gradients to spatial gradients
    # This step approximates how changes in pixel position affect the loss.
    G_x = sobel_filter(dL_dc_v, axis=0) # Gradient along x (rows)
    G_y = sobel_filter(dL_dc_v, axis=1) # Gradient along y (cols)
    # 5. Map spatial gradients back to vertex positions
    # The core approximation: dL/dv_p ~ {dL/dx_p, dL/dy_p}
    # This requires a rasterization derivative step that accumulates these 
    # spatial gradients back to the vertices based on barycentric coordinates.
    # Not given in the sources.
    gradients = accumulate_to_vertices(vertices, G_x, G_y)
    return gradients

def compute_loss_gradient(loss, image, target_image):
    """Computes gradient of loss w.r.t. image for Mean Squared Error."""
    return 2.0 * (image - target_image)

def sobel_filter(tensor, axis):
    """Applies a Sobel filter along the specified axis."""
    kernel_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    kernel_y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    kernel = kernel_x if axis == 0 else kernel_y
    H, W, C = len(tensor), len(tensor[0]), len(tensor[0][0])
    result = [[[0.0 for _ in range(C)] for _ in range(W)] for _ in range(H)]
    for h in range(H):
        for w in range(W):
            for c in range(C):
                val = 0.0
                for kh in range(3):
                    for kw in range(3):
                        ph = h + kh - 1
                        pw = w + kw - 1
                        if 0 <= ph < H and 0 <= pw < W:
                            val += tensor[ph][pw][c] * kernel[kh][kw]
                result[h][w][c] = val
    return result

def accumulate_to_vertices(vertices, G_x, G_y):
    """
    Accumulates spatial gradients back to vertices.
    Not given in the sources. This step requires the specific implementation 
    of the rasterizer's gradient function to map pixel-space gradients 
    back to 3D vertex positions based on barycentric weights.
    """
    pass
```

**Parameters:**
*   **Differential Filter:** Typically a Sobel filter [S1, unofficial].
*   **Weights:** In the basic OpenDR formulation, $\tilde{w}_i = 1$ is used for the differential filter context [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Only Gradients:** Standard approximated gradients are only non-zero for pixels on the triangle boundary; interior pixels have zero gradient with respect to vertex positions [S1, unofficial].
*   **Poor Local Minima:** Because standard gradients are local and ignore the loss landscape, optimization can get stuck in poor local minima [S1, unofficial].
*   **Uncovered Pixels:** Standard derivatives cannot be used for pixels not covered by primitives, leading to a lack of objective awareness [S1, unofficial].
*   **Objective Misalignment:** Without loss-aware gradients, vertex displacement may not minimize the specific objective (e.g., image reconstruction error) [S1, unofficial].

## Subtopics

### Local Approximated Gradients
A simplified variant that retains the standard rasterizer but uses local spatial derivatives without full loss-awareness, reverting to a simpler form similar to the original OpenDR approach [S1, unofficial]. Chosen when computational efficiency is prioritized over optimization guidance [G]. Link: [Local Approximated Gradients](local-approximated-gradients.md).

### Neural 3D Mesh Renderer (NMR) Gradients
Introduced by Kato et al. to overcome OpenDR's limitations by initially proposing non-local, loss-aware gradients, but later replaced with local gradients for efficiency [S1, unofficial]. Chosen when balancing gradient quality and speed for mesh-based tasks [G]. Link: [Neural 3D Mesh Renderer](neural-3d-mesh-renderer.md).

## Operating characteristics
*   **Time Complexity:** Depends on the rasterization derivative implementation. The use of differential filters (Sobel) computes pixel derivatives with respect to vertex positions [S1, unofficial].
*   **Memory Complexity:** Requires storing the loss gradient tensor $\frac{\partial L}{\partial c_v}$ and intermediate spatial gradients [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Provides useful gradients for optimization where standard autodiff fails (zero gradients). It is objective-aware, guiding vertices towards minimizing the specific loss [S1, unofficial].
*   **Limitations:** Gradients are approximate and may not be accurate for complex occlusions or non-planar surfaces. The method relies on the assumption that local planarity approximates occlusion boundaries [S1, unofficial].
*   **When to Use:** When using a standard rasterizer and needing to optimize vertex positions for image-based tasks, especially when local minima are a concern [S1, unofficial].
*   **When Not to Use:** When high accuracy is required for complex geometry or when computational efficiency is critical (local gradients are preferred) [S1, unofficial].

## Background
Approximated spatial gradients were introduced by Loper and Black in the OpenDR renderer (2014), which was the first general-purpose differentiable renderer [S1, unofficial][S2]. Non-local approximated gradients were later proposed by Kato et al. in the Neural 3D Mesh Renderer (NMR) paper (2018) to address OpenDR's limitations regarding localness and objective awareness [S1, unofficial]. The authors of NMR later reverted to local gradients similar to OpenDR to reduce computational complexity [S1, unofficial]. The method is part of the broader family of differentiable rendering techniques that approximate the rasterization process to enable gradient-based optimization [S2].

## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S2] Differentiable Rendering - 可微渲染：从2D 学习3D, https://www.ultralytics.com/zh/glossary/differentiable-rendering, fetched 2026-10-30
