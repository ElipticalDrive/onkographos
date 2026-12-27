# iVR-GS Training


## Overview
iVR-GS Training is the optimization procedure for Inverse Volume Rendering Gaussian Splatting (iVR-GS) [S1, S2]. It solves the problem of inefficient and unstable joint optimization of base geometry and editable deformation fields in 3D Gaussian Splatting by decoupling the process into two distinct stages: first establishing a robust base 3DGS model, then refining editable Gaussian primitives on top of it [S1]. This approach accelerates convergence and reduces memory footprint compared to one-stage training while maintaining reconstruction quality [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images/views of a scene, initial 3D Gaussian parameters (position $\mu$, scale $s$, rotation $q$, opacity $o$), and semantic segmentation masks for scene components [S1, S2].
*   **Outputs:** Optimized Gaussian parameters including geometry attributes $\{\mu_i, s_i, q_i, o_i\}$ and editable shading attributes $\{k_{ai}, k_{di}, k_{si}, \Delta c_i, \beta_i\}$, plus normal vectors $n_i$ [S2].

**Data Structures:**
Each Gaussian primitive $i$ stores:
*   Geometry: $\mu_i \in \mathbb{R}^3$ (center), $s_i \in \mathbb{R}^3$ (scale), $q_i \in \mathbb{R}^4$ (quaternion rotation), $o_i \in \mathbb{R}$ (opacity) [S2].
*   Shading/Editable: $k_{ai}, k_{di}, k_{si} \in \mathbb{R}$ (ambient, diffuse, specular coefficients), $\Delta c_i \in \mathbb{R}^3$ (color offset), $\beta_i \in \mathbb{R}$ (light magnitude scaling) [S2].
*   Normal: $n_i \in \mathbb{R}^3$ (unit normal vector) [S2].

**Training Steps:**
1.  **Stage 1: Base 3DGS Optimization (30,000 iterations).** Optimize the base geometry attributes $\{\mu_i, s_i, q_i, o_i\}$ using the standard 3DGS optimization pipeline [S1].
2.  **Stage 2: Editable Gaussian Optimization (10,000 iterations).** Initialize editable attributes $\{k_{ai}, k_{di}, k_{si}, \Delta c_i, \beta_i\}$ and normals $n_i$ [S2]. Optimize geometry attributes using the original 3DGS optimization schedule, while optimizing normal and shading attributes with a learning rate of 0.01 for 10,000 iterations [S1].

**Loss Function:**
The total loss $L$ is a weighted sum of image reconstruction loss and regularization terms [S1]:
$$ L = \lambda_{L1} L_{L1} + \lambda_{SSIM} L_{SSIM} + \lambda_{L1\_reg} L_{L1\_reg} + \lambda_{norm} L_{norm} $$
Where:
*   $L_{L1}$ is the L1 reconstruction error between rendered and ground truth images [S1].
*   $L_{SSIM}$ is the Structural Similarity Index Measure loss [S1].
*   $L_{L1\_reg}$ is an L1 regularization term applied to editable Gaussian attributes during Stage 2 [S1].
*   $L_{norm}$ is the normal consistency loss [S1].

**Parameters:**
*   $\lambda_{L1} = 0.8$
*   $\lambda_{SSIM} = 0.2$
*   $\lambda_{L1\_reg} = 0.1$ (applied only in Stage 2) [S1].
*   $\lambda_{norm} = 0.01$ (applied only in Stage 2) [S1].
*   Learning rate for normal and shading attributes: $0.01$ [S1].
*   Learning rate for other attributes (e.g., opacity $o$): Same as original 3DGS optimization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_ivr_gs(input_views, initial_gaussians, base_iters=30000, editable_iters=10000):
    """
    Train iVR-GS model in two stages.
    :param input_views: List of input view images and camera poses.
    :param initial_gaussians: Initial Gaussian parameters.
    :param base_iters: Number of iterations for Stage 1.
    :param editable_iters: Number of iterations for Stage 2.
    :return: Optimized Gaussian parameters.
    """
    gaussians = initial_gaussians
    optimizer = Adam(gaussians.parameters())
    
    # Stage 1: Base 3DGS Optimization (30,000 iterations) [S1]
    for _ in range(base_iters):
        view = random.choice(input_views)
        # Standard differentiable splatting forward pass [G]
        rendered = forward_splatting(gaussians.geometry, view.camera)
        # Composite reconstruction loss [S1]
        loss = 0.8 * l1_loss(rendered, view.image) + 0.2 * ssim_loss(rendered, view.image)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    # Stage 2: Editable Gaussian Optimization (10,000 iterations) [S1]
    # Initialize shading attributes and normals [S2]
    initialize_shading(gaussians)
    
    for _ in range(editable_iters):
        view = random.choice(input_views)
        rendered = forward_splatting(gaussians, view.camera)
        loss_recon = 0.8 * l1_loss(rendered, view.image) + 0.2 * ssim_loss(rendered, view.image)
        loss_reg = l1_loss(gaussians.shading) * 0.1
        loss_norm = normal_consistency_loss(gaussians.normals) * 0.01
        total_loss = loss_recon + loss_reg + loss_norm
        optimizer.zero_grad()
        total_loss.backward()
        # Update with split learning rates: 0.01 for shading/normals, base LR for geometry [S1]
        apply_adam_step(optimizer, lr_shading=0.01, lr_geometry=base_lr)
        
    return gaussians
```

## Subtopics

### Composability of iVR-GS Models
A feature allowing multiple independently trained iVR-GS models (basic scenes) to be combined by simply concatenating their Gaussian parameters [S2]. To use this, train one basic iVR-GS model for each segmented component in the scene, then combine models by concatenating their Gaussian parameters to reconstruct the complete VolVis scene or view individual components [S2]. This enables users to view each semantic component individually or reconstruct the complete scene [S2].

## Operating characteristics
*   **Time Complexity:** Two-stage training requires 40,000 total iterations (30,000 base + 10,000 editable) [S1].
*   **Memory Complexity:** Depends on scene size and resolution. For example, on a $1024 \times 1024 \times 1080$ volume, CPU/GPU memory usage is 12.3 GB/7.1 GB [S1].
*   **Performance:** Rendering time varies by scene size; e.g., 361 ms for $1024 \times 1024 \times 1080$, 59 ms for $256 \times 256 \times 256$, 1651 ms for $2048 \times 2048 \times 2048$, and 212 ms for $864 \times 864 \times 864$ [S1].
*   **Strengths:** Decoupled training improves stability and convergence speed compared to joint optimization [S1]. Supports composability for modular scene editing [S2].
*   **Limitations:** Requires semantic segmentation for composability [S2].

## Background
iVR-GS Training was introduced in the iVR-GS paper [S1] and further applied in the NLI4VolVis framework [S2]. It builds upon the original 3DGS optimization method [S1] by adding editable shading attributes and a two-stage training strategy to handle volume visualization tasks [S1, S2].

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
[S2] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
