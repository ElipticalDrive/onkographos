# RGBXY Derivatives with Optimal Transport (DROT)

Also called: Basic, Hybrid

## Overview
RGBXY Derivatives with Optimal Transport (DROT) is a differentiable rendering method that associates each screen-space pixel with a visible 3D geometric point (point proxy) to compute 5D RGBXY derivatives, measuring how 3D RGB color and 2D projected screen-space position change with respect to scene parameters [S1]. It combines these dense derivatives with an optimal transport-based loss function to find pixel matching between rendered and target images, solving the convergence problem in inverse rendering when initial and target object locations are not close [S1]. Unlike traditional methods that rely on sparse, local per-pixel color derivatives and L2 loss, DROT captures global and long-range object motions, making it superior for optimizing global translations and rotations [S1].

## How it works
**Inputs:**
*   Scene parameters $\theta$ (transformations including translation within X-Z plane and rotation around Y axis for furniture models) [S1].
*   Target image $I_{\text{target}}$ (resolution $256 \times 256$ in experiments) [S1].
*   Scene geometry (e.g., triangle meshes) [S1].
*   Camera parameters are not specified in the sources [G].

**Outputs:**
*   Optimized scene parameters $\theta^*$ [S1].
*   Rendered image $I_{\text{rendered}}$ [S1].

**Data Structures:**
*   **Point Proxy:** For each pixel $(u, v)$ in the rendered image, the point proxy is the visible 3D geometric point on the mesh covered by the center of the pixel [S1].
*   **RGBXY Derivative Vector:** A 5-dimensional vector for each point proxy containing partial derivatives of the 3D RGB color values and the 2D screen-space coordinates $(X, Y)$ with respect to $\theta$ [S1].

**Steps:**
1.  Associate each screen-space pixel with the visible 3D geometric point covered by the center of the pixel, referred to as the point proxy [S1].
2.  For each point proxy, compute its 5D RGBXY derivatives to measure how its 3D RGB color and 2D XY screen-space position change with respect to desired scene parameters [S1].
3.  Leverage optimal transport to find a pixel matching between rendered and target images [S1].
4.  Design a novel loss function based on the pixel matching obtained from optimal transport [S1].
5.  Optimize scene parameters using the computed gradients from the loss function [S1].

**Formulas:**
The derivative vector $D$ for a proxy is defined as:
$$ D = \left[ \frac{\partial C_r}{\partial \theta}, \frac{\partial C_g}{\partial \theta}, \frac{\partial C_b}{\partial \theta}, \frac{\partial X}{\partial \theta}, \frac{\partial Y}{\partial \theta} \right]^T $$
where $C_r, C_g, C_b$ are the red, green, and blue color components, and $X, Y$ are the screen-space coordinates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_scene(scene_params, target_image, camera, mesh):
    # Standard gradient descent optimizer [G]
    lr = 0.01
    max_iterations = 1000  # Not given in the sources.
    width, height = target_image.shape[1], target_image.shape[0]

    for iteration in range(max_iterations):
        # 1. Render scene and identify point proxies
        rendered_image, depth_buffer = render_scene(scene_params, camera, mesh)
        point_proxies = []
        for u in range(width):
            for v in range(height):
                ray = camera.get_ray(u, v)
                hit_point, hit_color = mesh.intersect(ray)
                if hit_point is not None:
                    point_proxies.append({'pixel': (u, v), 'point': hit_point, 'color': hit_color})

        # 2. Compute RGBXY derivatives for each point proxy
        derivatives = []
        for proxy in point_proxies:
            # Exact derivative computation method is not given in the sources.
            d_color = compute_color_derivatives(proxy['color'], scene_params)
            d_screen = compute_screen_derivatives(proxy['pixel'], scene_params)
            # Concatenate 5D derivative vectors
            derivatives.append(d_color + d_screen)

        # 3. Optimal Transport Matching
        # Exact cost function is not given in the sources.
        cost_matrix = compute_cost_matrix(rendered_image, target_image)
        matching = solve_optimal_transport(cost_matrix)

        # 4. Compute Loss
        # Exact loss formulation is not given in the sources.
        loss = compute_drot_loss(matching, derivatives, rendered_image, target_image)

        # 5. Optimize
        gradients = compute_gradients(loss, scene_params)
        for i in range(len(scene_params)):
            scene_params[i] -= lr * gradients[i]

    return scene_params

def render_scene(params, camera, mesh):
    # Standard differentiable rasterization. Not given in the sources.
    pass

def compute_color_derivatives(color, params):
    # Not given in the sources.
    pass

def compute_screen_derivatives(screen_pos, params):
    # Not given in the sources.
    pass

def compute_cost_matrix(img1, img2):
    # Not given in the sources.
    pass

def solve_optimal_transport(cost_matrix):
    # Standard linear sum assignment. Not given in the sources.
    pass

def compute_drot_loss(matching, derivatives, img1, img2):
    # Not given in the sources.
    pass
```

**Parameters:**
*   Optimization variables: transformations including translation within X-Z plane and rotation around Y axis for furniture models [S1].
*   Rendering resolution for optimization: $256 \times 256$ rasterized images [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Occlusions or self-intersections can lead to incorrect proxies [G].
*   **Boundaries:** The optimal transport step is designed to capture global and long-range object motions, even when initial and target positions are far apart [S1].
*   **Degenerate Input:** If the mesh has no visible surface for a pixel (e.g., background), the point proxy is undefined [G].
*   **Assumption:** The method assumes a foreground object covers the pixels of interest [G].

## Subtopics

### Basic
The core DROT method using RGBXY derivatives and optimal transport [S1]. It is chosen when global object motions need to be optimized from a distant initialization [S1]. It sets itself apart from Hybrid by relying solely on dense derivatives and optimal transport without traditional color derivatives [S1]. [Link](4973-differentiable-rendering-and-sampling-methods.md)

### Hybrid
A combination of DROT with traditional differentiable rendering methods [S1]. It is chosen to further improve accuracy in inverse rendering tasks by leveraging the strengths of both approaches [S1]. It sets itself apart from Basic by integrating standard per-pixel color derivatives alongside RGBXY derivatives [S1]. [Link](4973-differentiable-rendering-and-sampling-methods.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:**
    *   **Bedroom Scene:** Basic method achieves MAE 6.084mm / PSNR 30.07; Hybrid achieves MAE 5.580mm / PSNR 30.87. Compared against PyTorch3D (447.4/15.01) and Nvdiffrast (449.4/14.72) [S1].
    *   **Living Room Scene:** Basic method achieves MAE 8.562mm / PSNR 29.52; Hybrid achieves MAE 7.903mm / PSNR 35.95. Compared against PyTorch3D (278.9/16.91) and Nvdiffrast (317.3/16.56) [S1].
*   **Scaling:** Not given in the sources. [S1]
*   **Strengths:** Dense RGBXY derivatives and optimal transport allow for robust convergence in inverse rendering, especially for global and long-range object motions when initial and target positions are far apart [S1].
*   **Limitations:** Traditional differentiable rendering approaches are hard to converge when initial and target object locations are not close, and per-pixel color derivatives are sparse and local [S1].
*   **When to use:** Automatic furniture layout adjustment and other inverse rendering tasks where global object motions need to be optimized from a distant initialization [S1].
*   **When not to use:** Fine-scale geometry refinement with sufficiently overlapped and aligned image regions, where traditional per-pixel color derivatives are naturally well suited [S1].

## Background
RGBXY Derivatives with Optimal Transport (DROT) was introduced by Jiankai Xing, Houde Qian, and Kun Xu from BNRist, Department of CS&T, Tsinghua University, China [S1]. The method is inspired by Lagrangian fluid simulation and aims to address the convergence issues in inverse rendering optimizations [S1]. It was presented in the paper "Differentiable Rendering Using RGBXY Derivatives and Optimal Transport" [S1].

## Sources
[S1] Differentiable Rendering Using RGBXY Derivatives and Optimal Transport, https://doi.org/10.1145/3550454.3555479, fetched 2026-10-27
