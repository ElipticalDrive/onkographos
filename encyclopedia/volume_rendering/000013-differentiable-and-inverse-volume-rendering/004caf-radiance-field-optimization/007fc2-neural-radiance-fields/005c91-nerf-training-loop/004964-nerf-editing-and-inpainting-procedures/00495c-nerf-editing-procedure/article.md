# NeRF Editing Procedure
## Overview
The NeRF Editing Procedure modifies a pre-trained Neural Radiance Field (NeRF) to achieve visual changes such as object removal, colorization, or geometric transformation by applying selection-based transforms directly during ray marching [S1]. It distinguishes itself from standard NeRF training by querying an auxiliary selection field (e.g., a Distilled Feature Field) to identify a region of interest, then applying direct density or color modifications before volume rendering [S1]. Unlike methods that rely solely on iterative diffusion distillation, this procedure explicitly defines how ray-marching queries are transformed based on selection probabilities [S1]. It builds on [NeRF Editing and Inpainting Procedures](12494-nerf-editing-and-inpainting-procedures.md) for the underlying optimization loop and loss formulation [G].

## How it works
The method operates on a pre-trained NeRF $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G]. The core mechanism applies direct geometric or photometric transforms to sampled points based on a selection probability field before rendering [S1].

**Inputs:**
*   Pre-trained NeRF model $f_\theta$ [G].
*   Scene bounds for ray sampling [G].
*   A selection field $p(\mathbf{x}) \in [0, 1]$ identifying the Region of Interest (ROI), typically derived from a Distilled Feature Field (DFF) or 2D masks [S1].
*   Edit type specification (deletion, colorization, translation/rescaling) [S1].
*   Optimization hyperparameters: learning rate, number of epochs, and loss weights $\lambda_{guidance}, \lambda_{reg}$ [G].

**Outputs:**
*   Edited NeRF model with updated parameters $\theta'$ [G].

**Data Structures:**
*   **NeRF Model:** A multi-layer perceptron (MLP) or hash grid encoding mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and view-dependent color $\mathbf{c}$ [G].
*   **Selection Field:** A scalar field $p(\mathbf{x}) \in [0, 1]$ indicating the probability that coordinate $\mathbf{x}$ belongs to the target edit region [S1].
*   **Ray Buffer:** A batch of rays $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ sampled within scene bounds [G].

**Numbered Steps:**

1.  **Ray Sampling:** Sample $N$ points $\{t_1, \dots, t_N\}$ along each ray $\mathbf{r}$ within the scene bounds, generating 3D coordinates $\mathbf{x}_i = \mathbf{r}(t_i)$ [S1].
2.  **Selection Query:** For each point $\mathbf{x}_i$, query the auxiliary selection field to obtain a probability $p_i \in [0, 1]$ that $\mathbf{x}_i$ matches the edit query [S1].
    *   Define "selected" if $p_i > \tau$ (user-defined threshold), otherwise "not selected" [S1].
    *   *Alternative:* Use soft mixing proportional to $p_i$ without a hard threshold [S1].
3.  **Transform Application:** Determine the effective density $\sigma'_i$ and color $\mathbf{c}'_i$ for each point based on selection status:
    *   **If not selected:** Compute $\sigma_i = f_\theta(\mathbf{x}_i, \mathbf{d})$ and $\mathbf{c}_i = f_\theta(\mathbf{x}_i, \mathbf{d})$ using the original NeRF [S1].
    *   **If selected:** Apply the specific edit transform:
        *   **Deletion:** Set $\sigma'_i = 0$ [S1].
        *   **Color Editing:** Compute $\sigma_i, \mathbf{c}_i$ via NeRF, then transform color $\mathbf{c}'_i = b(\mathbf{c}_i)$ using a colorization function $b$ (e.g., from a 2D image-to-image model) [S1].
        *   **Translation/Rescaling:** Compute the inverse transformation $\mathbf{x}_0 = g^{-1}(\mathbf{x}_i)$ [S1].
            *   If $\mathbf{x}_0$ is also selected, query NeRF for $\sigma_0, \mathbf{c}_0$ at $\mathbf{x}_0$ [S1].
            *   If both $\mathbf{x}_i$ and $\mathbf{x}_0$ are selected with non-zero density, mix colors: $\mathbf{c}'_i = \frac{\alpha_i \mathbf{c}_i + \alpha_0 \mathbf{c}_0}{\alpha_i + \alpha_0}$, where $\alpha$ is the alpha value derived from density [S1].
            *   Otherwise, use $\mathbf{x}_0$ for density/color queries [S1].
4.  **Volume Rendering:** Perform standard volumetric rendering using the modified tuples $(\sigma'_i, \mathbf{c}'_i)$ to produce the rendered image $\hat{I}$ [S1].
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i \alpha'_i \mathbf{c}'_i, \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma'_j \delta_j\right) $$
    where $\delta_i = t_{i+1} - t_i$ and $\alpha'_i = 1 - \exp(-\sigma'_i \delta_i)$ [G].
5.  **Loss Computation:** Calculate the total loss $L$ [G]:
    $$ L = L_{render}(\hat{I}, I_{target}, M) + \lambda_{guidance} L_{guidance}(\hat{I}, \text{priors}, M) + \lambda_{reg} L_{reg}(\theta) $$
    *   $L_{render}$: Photometric loss (e.g., L1 or MSE) on masked pixels [G].
    *   $L_{guidance}$: Guidance loss from external priors (e.g., diffusion score distillation or semantic consistency) [G].
    *   $L_{reg}$: Regularization term (e.g., density smoothness or parameter decay) [G].
6.  **Optimization:** Backpropagate $L$ and update $\theta$ using an optimizer (e.g., Adam) [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_depths(origins, directions, scene_bounds, num_samples):
    """Sample depths uniformly between scene bounds."""
    t_min, t_max = scene_bounds
    t_vals = [t_min + (t_max - t_min) * (i + 0.5) / num_samples for i in range(num_samples)]
    return t_vals

def volume_render(sigma_list, color_list, t_vals):
    """Pure Python volume rendering matching the formula in Step 4."""
    N = len(t_vals)
    rendered_color = [0.0, 0.0, 0.0]
    T = 1.0
    for i in range(N):
        delta = t_vals[i+1] - t_vals[i] if i < N - 1 else 0.01
        alpha = 1.0 - math.exp(-sigma_list[i] * delta)
        for k in range(3):
            rendered_color[k] += T * alpha * color_list[i][k]
        T *= (1.0 - alpha)
        if T < 1e-4:
            break
    return rendered_color

def colorization_function(c_raw):
    """Placeholder for 2D colorization transform (e.g., Instruct-Pix2Pix)."""
    # Standard implementation applies a learned color mapping or diffusion step.
    # Here we return the raw color as a baseline; in practice, replace with b(c).
    return c_raw

def edit_nerf_forward(nerf_model, dff_model, rays_origins, rays_directions, t_vals, edit_type, threshold, inverse_transform=None):
    """
    Single forward pass for NeRF editing with selection-based transforms.
    rays_origins: list of [ox, oy, oz]
    rays_directions: list of [dx, dy, dz]
    t_vals: list of sampled depths
    Returns: list of rendered colors [[r, g, b], ...]
    """
    N = len(t_vals)
    B = len(rays_origins)
    rendered_colors = []

    for b in range(B):
        ox, oy, oz = rays_origins[b]
        dx, dy, dz = rays_directions[b]
        dir_vec = [dx, dy, dz]
        T = 1.0
        color = [0.0, 0.0, 0.0]

        for i in range(N):
            t = t_vals[i]
            xyz = [ox + t * dx, oy + t * dy, oz + t * dz]

            # Query selection probability
            p = dff_model.query(xyz)
            selected = p > threshold

            # Compute raw density and color
            sigma_raw, c_raw = nerf_model(xyz, dir_vec)

            # Apply transforms based on selection
            if selected:
                if edit_type == 'deletion':
                    sigma = 0.0
                    c = c_raw
                elif edit_type == 'color_edit':
                    sigma = sigma_raw
                    c = colorization_function(c_raw)
                elif edit_type == 'translation':
                    if inverse_transform is None:
                        raise ValueError("Inverse transform required for translation")
                    xyz_0 = inverse_transform(xyz)
                    p_0 = dff_model.query(xyz_0)
                    selected_0 = p_0 > threshold
                    sigma_0, c_0 = nerf_model(xyz_0, dir_vec)

                    if selected_0:
                        # Mix colors by alpha ratio as per [S1]
                        delta = t_vals[i+1] - t_vals[i] if i < N - 1 else 0.01
                        alpha_x = 1.0 - math.exp(-sigma_raw * delta)
                        alpha_0 = 1.0 - math.exp(-sigma_0 * delta)
                        total_alpha = alpha_x + alpha_0
                        c = [(alpha_x * c_raw[k] + alpha_0 * c_0[k]) / total_alpha for k in range(3)]
                        sigma = sigma_raw
                    else:
                        sigma = sigma_0
                        c = c_0
                else:
                    sigma = sigma_raw
                    c = c_raw
            else:
                sigma = sigma_raw
                c = c_raw

            # Volume rendering accumulation
            delta = t_vals[i+1] - t_vals[i] if i < N - 1 else 0.01
            alpha = 1.0 - math.exp(-sigma * delta)
            for k in range(3):
                color[k] += T * alpha * c[k]
            T *= (1.0 - alpha)
            if T < 1e-4:
                break

        rendered_colors.append(color)
    return rendered_colors
```

**Parameters:**
*   $\tau$: Selection threshold. Typical value: 0.5 [S1].
*   $\lambda_{guidance}$: Weight for guidance loss. Typical value: 1.0 [G].
*   $\lambda_{reg}$: Weight for regularization. Typical value: 0.1 [G].

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts:** When translating objects, the boundary between the original and transformed position may exhibit artifacts if alpha mixing is not handled correctly [S1].
*   **Precision:** Floating-point precision in depth sampling can affect selection accuracy near object boundaries [G].
*   **Degenerate Input:** If the selection field $p$ is uniformly low, no edits occur; if uniformly high, the entire scene may be affected [S1].

## Subtopics

### [Local Editing via SAM and Depth Propagation](13674-local-editing-via-sam-and-depth-propagation.md)
A technique to edit specific objects within a NeRF without altering the background, using 2D segmentation masks propagated across views via depth information. It solves the problem where existing methods induce simultaneous changes in both background and foreground, contradicting user intentions to alter distinct objects. It sets itself apart by using depth-based reprojection to ensure multi-view consistency of the segmentation mask, allowing exclusive modification of the target instance while leaving the background intact. Builds on [NeRF Editing Procedure](12491-nerf-editing-procedure.md).

### [NeRF-In](14843-nerf-in.md)
NeRF-In is a 3D inpainting method that removes undesired objects from a scene by training a Neural Radiance Field (NeRF) to match 2D inpainted images generated by a Masked Scene Transformer (MST) network. It differs from sibling methods like [Local Editing via SAM and Depth Propagation](13674-local-editing-via-sam-and-depth-propagation.md) by relying on a pre-trained 2D inpainting model to provide both color and depth guidance, rather than propagating edits through geometric constraints alone. The method solves the problem of 3D object removal by minimizing pixel reconstruction errors against these 2D guides.

### ViCA-NeRF Warm-Up
A strategy to efficiently warm up the editing process by blending edits directly before the entire editing process, accelerating editing while preserving consistency [S2].
**Step:** Randomly select a view to edit, and project the edited view onto all other views [S2].
**Formula:**
$$ I_i' = \lambda I_i \odot m_w + (1 - \lambda) I_{i,j} \odot m_w + I_i \odot (1 - m_w) $$
**Parameters:**
*   $m_w$: Binary mask for the projected area [S2].
*   $\lambda$: Hyperparameter controlling the ratio preserved from the original pixel value [S2].

### NeRF-RPN Application
**Step:** Edit the scene by setting the density inside the proposal bounding box to zero when rendering [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and points per ray, plus the cost of querying the auxiliary selection field (DFF) and external guidance models (e.g., diffusion models) [S1, S2].
*   **Memory Complexity:** Proportional to the NeRF model size and the auxiliary feature field (DFF) size [S1].
*   **Strengths:** Flexible; supports various edit types (deletion, colorization, transformation) through modular transform functions [S1]. Ensures multi-view consistency via the NeRF's implicit representation [G].
*   **Limitations:** Requires a pre-trained NeRF and often an auxiliary model (DFF, diffusion) [S1, S2]. Quality depends heavily on the accuracy of the selection mask/probability field [S1].
*   **When to Use:** When precise, localized edits are required in a 3D scene, and multi-view consistency is critical [G].
*   **When Not to Use:** For global scene stylization where local consistency is less important than global coherence, or when computational resources for auxiliary models are unavailable [G].

## Background
The NeRF Editing Procedure originates from the need to manipulate 3D scenes represented by Neural Radiance Fields beyond simple training. Key developments include the use of Distilled Feature Fields (DFF) for selection-based editing [S1] and the application of Region Proposal Networks (RPN) for object-specific editing [S3]. The framework builds on the foundational NeRF training loop [G] but extends it with explicit selection mechanisms and external guidance losses.

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S2] ViCA-NeRF: View-Consistency-Aware 3D Editing of Neural Radiance Fields, https://arxiv.org/abs/2402.00864v1, fetched 2026-10-26
[S3] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
