# NeRF Training Configuration

Also called: DTU Data Preparation, DTU Dataset Splitting and Preprocessing for pixelNeRF, NeRF Training Loop Configuration, NeRF Training Setup, Sparsity Prior, Sparsity Regularization, pixelNeRF DTU Protocol

## Overview
NeRF Training Configuration defines the specific hyperparameters, data preprocessing, and regularization strategies required to optimize a Neural Radiance Field (NeRF) from multi-view images. It solves the problem of stable convergence and efficient memory usage during the differentiable volume rendering optimization process. It differs from standard NeRF implementations by introducing a sparsity prior to prevent arbitrary geometry generation in unobserved regions, which is critical for subsequent octree-based compression [S2, unofficial]. It also specifies rigorous data splitting and augmentation protocols for real-world datasets like DTU to ensure robust cross-scene generalization [S1].

## How it works
The training configuration consists of data preparation, the optimization loop, and specific regularization losses.

### Inputs and Outputs
*   **Inputs:** Multi-view RGB images, camera intrinsics (focal length, image dimensions), and camera extrinsics (pose).
*   **Outputs:** Optimized neural network weights for the coarse and fine NeRF models, producing a continuous volumetric scene representation.

### Data Structures and Layouts
*   **Dataset Split (DTU):**
    *   **Training Scans:** All DTU scans except 1, 2, 7, 25, 26, 27, 29, 39, 51, 54, 56, 57, 58, 73, 83, 111, 112, 113, 115, 116, 117 [S1].
    *   **Testing Scans:** 8, 21, 30, 31, 34, 38, 40, 41, 45, 55, 63, 82, 103, 110, 114 [S1].
    *   **Input View Indices (Prefix for few-shot):** 25, 22, 28, 40, 44, 48, 0, 8, 13 [S1].
    *   **Excluded Test Views (Bad Exposure):** 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 36, 37, 38, 39 [S1].
*   **Checkpoint Format:** A dictionary containing:
    *   `epoch`: Current epoch number.
    *   `coarse_model_state_dict`: Weights for the coarse NeRF.
    *   `fine_model_state_dict`: Weights for the fine NeRF.
    *   `optimizer_state_dict`: Optimizer state.
    *   Saved as a `.pt` file [S4, unofficial].

### Numbered Steps
1.  **Data Preprocessing:**
    *   Downsample all input images to a resolution where the shorter side is 400 pixels (e.g., $400 \times 300$) [S1][S4, unofficial].
    *   Adjust the world scale of the 3D scans by a factor of $1/300$ [S1].
    *   Extract camera intrinsics: height, width, and focal length. Construct the intrinsic matrix:
        $$
        K = \begin{bmatrix}
        \text{focal\_length} & 0 & 0.5 \times \text{width} \\
        0 & \text{focal\_length} & 0.5 \times \text{height} \\
        0 & 0 & 1
        \end{bmatrix}
        $$
        [S4, unofficial].
2.  **Data Loading:**
    *   Create a `DataLoader` with `batch_size=1` and `shuffle=True` [S4, unofficial].
    *   Load datasets using a `BlenderDataset`-compatible loader with the specified resolution [S4, unofficial].
3.  **Model Initialization:**
    *   Initialize two NeRF models: a **coarse** model and a **fine** model [S4, unofficial].
    *   Combine parameters from both models for optimization [S4, unofficial].
4.  **Optimizer Setup:**
    *   Initialize the Adam optimizer with learning rate $\eta = 5 \times 10^{-4}$ and betas $(\beta_1=0.9, \beta_2=0.999)$ [S4, unofficial].
5.  **Training Loop:**
    *   For each training step:
        a.  Sample a batch of rays from the training images [S4, unofficial].
        b.  Apply **random color jitter** augmentation equally to all views of the current object [S1].
        c.  Render colors using the coarse and fine NeRFs via volume rendering [S2, unofficial].
        d.  Compute the primary loss $\mathcal{L}_{\text{RGB}}$ (Mean Squared Error between predicted and target colors) [S4, unofficial][S2, unofficial].
        e.  Compute the **Sparsity Loss** $\mathcal{L}_{\text{sparsity}}$ (see Formula below) [S2, unofficial].
        f.  Compute total loss: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RGB}} + \beta_s \mathcal{L}_{\text{sparsity}}$ [S3].
        g.  Backpropagate and update weights [S4, unofficial].
6.  **Evaluation:**
    *   Evaluate using 1, 3, 6, or 9 informative input views (prefix of the input view indices list) [S1].
    *   Calculate image metrics (PSNR, SSIM, LPIPS) on the remaining views [S1].

### Formulas
**Volume Rendering:**
The predicted color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ is:
$$
\hat{C}(\mathbf{r}) = \sum_{i=0}^N T_i (1 - \exp(-\sigma_i \delta_i)) c_i
$$
where $T_i = \exp \left( -\sum_{j=0}^{i-1} \sigma_j \delta_j \right)$, $\sigma_i$ is density, $c_i$ is color, and $\delta_i$ is the distance between samples [S2, unofficial].

**Sparsity Loss:**
To encourage empty space in unobserved regions, a sparsity prior is applied to $K$ uniformly random points within the bounding box:
$$
\mathcal{L}_{\text{sparsity}} = \frac{1}{K} \sum_{k=1}^K |1 - \exp(-\delta \sigma_k)|
$$
where $\sigma_k$ are density values at the random points, $\delta$ is an exponential scaling factor, and the term penalizes densities that are not close to 0 (transparent) or 1 (fully opaque after scaling) [S2, unofficial][S3].

### Parameters
*   **Sparsity Loss Weight ($\beta_s$):** 0.01 [S3].
*   **Exponential Scaling Factor ($\delta$):** 0.1 [S3].
*   **Training Iterations:** 400,000 for baseline NeRFs [S1].
*   **Ray Batch Size:** 128 for baseline NeRFs [S1].
*   **Learning Rate:** $5 \times 10^{-4}$ [S4, unofficial].
*   **Image Resolution:** 400 (shorter side) [S1][S4, unofficial].

### Edge Cases and Pitfalls
*   **Convergence Failure:** NeRF may fail to converge in 5 cases (e.g., Scan 82 "smurf") when given 6 or 9 views, likely due to exposure variation in the DTU dataset [S1].
    *   *Mitigation:* Initialize the model with weights from the same scene trained with 3 fewer views, then train for an additional ~200,000 iterations [S1].
*   **Solid Background:** Without the sparsity prior, NeRF can converge to a solution where unobserved portions or the background are solid, degrading the spatial resolution of subsequent octree-based representations [S2, unofficial].
*   **Checkpoint Epoch:** Model loading does not automatically restore the epoch number from the checkpoint file; this must be handled manually or ignored [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def compute_sparsity_loss(densities, delta=0.1):
    """
    Computes the sparsity loss for a batch of density values.
    densities: Tensor of shape (K,) containing density values sigma_k.
    delta: Exponential scaling factor.
    """
    # L_sparsity = (1/K) * sum(|1 - exp(-delta * sigma_k)|)
    term = 1.0 - torch.exp(-delta * densities)
    loss = torch.mean(torch.abs(term))
    return loss

def train_nerf_step(model_coarse, model_fine, optimizer, images, targets, intrinsics, extrinsics, beta_s=0.01, delta=0.1):
    """
    Performs one training step for NeRF with sparsity regularization.
    """
    optimizer.zero_grad()
    
    # 1. Sample rays and render colors
    # Assuming render function handles volume rendering equation
    # colors_coarse, densities_coarse = render(model_coarse, rays)
    # colors_fine, densities_fine = render(model_fine, rays)
    
    # Placeholder for actual rendering logic based on [S2, unofficial]
    # In practice, this involves sampling points along rays and accumulating color
    colors_coarse, densities_coarse = None, None # TODO: Implement ray marching
    colors_fine, densities_fine = None, None     # TODO: Implement ray marching
    
    # 2. Compute RGB Loss (MSE)
    # L_RGB = sum(||C - C_hat||_2^2)
    loss_rgb = nn.functional.mse_loss(colors_fine, targets)
    
    # 3. Compute Sparsity Loss
    # Sample K random points in bounding box (not along rays) for regularization
    # random_densities = model_coarse(random_points)
    # TODO: Implement random point sampling and density query
    random_densities = None 
    
    if random_densities is not None:
        loss_sparsity = compute_sparsity_loss(random_densities, delta)
    else:
        loss_sparsity = torch.tensor(0.0)
        
    # 4. Total Loss
    total_loss = loss_rgb + beta_s * loss_sparsity
    
    # 5. Backpropagate
    total_loss.backward()
    optimizer.step()
    
    return total_loss.item(), loss_rgb.item(), loss_sparsity.item()
```

## Subtopics

### [NeuS Training Loss](2535-neus-training-loss.md)
The NeuS training loss is a composite objective function used to optimize neural implicit surface representations (Signed Distance Fields or Unsigned Distance Fields) from multi-view images without 3D ground-truth supervision. It solves the problem of recovering sharp, high-fidelity geometry by replacing the standard NeRF density field with an SDF/UDF and regularizing it via volume rendering constraints. It differs from standard NeRF training by enforcing the Eikonal equation (gradient norm = 1) to ensure the field represents a true distance function, and by incorporating mask and sparsity losses to resolve the ambiguity between surface location and opacity in unobserved regions.

### NRFF (Neural Radiance Field with Feature Filtering)
NRFF is a method that uses a directional MLP to ingest an $8 \times 16 \times 2$ REE vector, replacing the roughness and IDE inputs used in Ref-NeRF [S5]. It differs from standard NeRF by introducing a feature sparsity regularization term $L_f = \frac{\beta}{|F|} \sum_{i=0}^{M-1} \frac{1}{\tau} |F_i|$ to encourage sparse feature representations [S5]. It is chosen when faster convergence per step is desired, as it excludes points with low weight from network processing [S5]. Pitfalls include the lack of per-component sigmoid activations, leading to negative radiance values for tint and specular components, and edge artifacts due to discarding points with alpha $< 10^{-3}$ [S5].

### NeuRBF Implementation Configuration
This configuration adapts NeRF training for Adaptive Radial Basis Functions (RBFs). It differs by fixing position and shape parameters of RBFs during training (no gradient backpropagation) as finetuning showed no significant gain [S6]. It uses vanilla PyTorch for adaptive RBFs and Instant NGP for grid-based parts, with reduced grid resolution to allocate parameters to RBFs [S6]. It is chosen for efficient 3D SDF and NeRF reconstruction using hybrid representations [S6].

## Operating characteristics
*   **Time Complexity:** Baseline NeRF training takes approximately 14 hours on an RTX Titan for 400,000 iterations [S1]. NRFF converges faster per epoch than Ref-NeRF but may require more epochs overall [S5].
*   **Memory Complexity:** Not given in the sources.
*   **Scaling:** The sparsity prior improves the efficiency of subsequent octree conversion by reducing unnecessary geometry in empty space [S2, unofficial].
*   **Strengths:** Prevents solid background artifacts; robust to exposure variations via color jitter; efficient octree conversion [S1][S2, unofficial].
*   **Limitations:** Can fail to converge with few views (6-9) on real-world data like DTU without warm-starting [S1]. Negative radiance values in variants like NRFF lack physical interpretation [S5].
*   **When to use:** When converting NeRF to sparse representations (e.g., PlenOctrees) or training on real-world datasets with exposure inconsistencies [S1][S2, unofficial].
*   **When not to use:** When high-fidelity per-component physical accuracy (e.g., specular/tint separation) is required without post-processing [S5].

## Background
The sparsity prior was introduced in the context of PlenOctrees for real-time rendering of NeRFs to facilitate efficient octree conversion by condensing volume density [S2, unofficial]. The DTU training configuration (pixelNeRF) was developed to enable cross-scene generalization and few-shot novel view synthesis, addressing the lack of standardized splits in the DTU dataset [S1]. The NRFF configuration was proposed to improve convergence speed and feature sparsity in specular NeRFs [S5]. The NeuRBF configuration combines adaptive RBFs with grid-based methods for efficient neural field representation [S6].

## Sources
[S1] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S2] PlenOctrees For Real-time Rendering of Neural Radiance Fields (NeRFs), http://alexyu.net/plenoctrees/, fetched 2026-10-28 (unofficial)
[S3] L0-Sampler: An L0Model Guided Volume Sampling for NeRF, https://doi.org/10.1109/cvpr52733.2024.02021, fetched 2026-11-04
[S4] charan2598/NeRF-PyTorch, https://github.com/charan2598/NeRF-PyTorch, fetched 2026-10-27 (unofficial)
[S5] Specularity in NeRFs: A Comparative Study of Ref-NeRF and NRFF, https://doi.org/10.5201/ipol.2025.562, fetched 2026-10-26
[S6] NeuRBF: A Neural Fields Representation with Adaptive Radial Basis Functions, https://doi.org/10.1109/iccv51070.2023.00386, fetched 2026-10-29
