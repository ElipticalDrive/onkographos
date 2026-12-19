# Direct Depth Supervision

Also called: Direct supervision, L1 depth loss, MSE depth loss

## Overview
Direct Depth Supervision is a regularization technique that enforces geometric consistency in neural radiance fields by minimizing the pixel-wise difference between the depth rendered by the volume rendering process and a ground-truth depth prior [S4]. It solves the ambiguity of scale and structure inherent in color-only supervision by providing explicit geometric constraints [S1]. Unlike indirect methods that supervise the distribution of weights or surface normals, this method directly penalizes errors in the expected depth value [S4]. It is distinguished from [Depth-Supervised NeRF](8687-depth-supervised-nerf.md) by its specific focus on the direct comparison of rendered and prior depth values using standard norms, and from [Indirect Depth Supervision (KL Loss)](10481-indirect-depth-supervision-kl-loss.md) which operates on the probability distribution of absorption rather than the expected value [S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A batch of $N_r$ camera rays $\{ \mathbf{r}_i \}_{i=1}^{N_r}$, the corresponding ground-truth depth values $\{ \hat{D}_i \}_{i=1}^{N_r}$ (from LiDAR, monocular estimation, or stereo), and the neural network parameters $\theta$ defining density $\sigma$ and color $\mathbf{c}$ [S4].
*   **Outputs:** A scalar loss value $\mathcal{L}_{\text{depth}}$ and gradients $\frac{\partial \mathcal{L}_{\text{depth}}}{\partial \theta}$ [G].

**Data Structures:**
*   **Rendered Depth ($\hat{D}$):** A tensor of shape $(N_r)$ or $(H, W)$ containing the expected depth for each ray/pixel [G].
*   **Ground Truth Depth ($\hat{D}_{\text{gt}}$):** A tensor of the same shape as $\hat{D}$, containing the prior depth values [G]. Invalid pixels (e.g., no LiDAR return) must be masked out before loss computation [G].

**Rendering Weights:**
The depth is computed using the standard differentiable volume rendering equation [G]. For a ray $\mathbf{r}$, sample points $t_i$ are drawn, and weights $w_i$ are calculated as:
$$ w_i = T_i (1 - \exp(-\sigma_i \delta_i)) $$
where $T_i = \prod_{j=1}^{i-1} (1 - \rho_j)$ is the accumulated transmittance, $\rho_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity, and $\delta_i = t_{i+1} - t_i$ [G]. The rendered depth is:
$$ \hat{D}(\mathbf{r}) = \sum_{i=1}^N w_i t_i $$

**Loss Formulas:**
Two primary norms are used [S4]:

1.  **L1 Loss (Mean Absolute Error):**
    $$ \mathcal{L}_{\text{L1}} = \frac{1}{S_1} \sum_{i=1}^{N_r} | \hat{D}_i - \hat{D}_{\text{gt}, i} | $$
    where $S_1$ is the number of pixels with valid depth [S2, unofficial].

2.  **MSE Loss (Mean Squared Error):**
    $$ \mathcal{L}_{\text{MSE}} = \frac{1}{S_1} \sum_{i=1}^{N_r} ( \hat{D}_i - \hat{D}_{\text{gt}, i} )^2 $$
    [S4].

**Parameters:**
*   **Weight ($w_d$):** The scalar weight applied to $\mathcal{L}_{\text{depth}}$ in the total training loss $\mathcal{L} = w_s \mathcal{L}_s + w_d \mathcal{L}_{\text{depth}} + \dots$ [S3]. Typical values are not specified in the sources [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def direct_depth_loss(rendered_depth, gt_depth, valid_mask):
    """
    Computes the direct depth supervision loss.
    
    Args:
        rendered_depth (list of float): Expected depth from volume rendering.
        gt_depth (list of float): Ground truth depth prior.
        valid_mask (list of bool): Boolean mask for valid depth pixels.
        
    Returns:
        float: Scalar loss value.
    """
    # Apply mask to filter out invalid depth measurements
    valid_rendered = [r for r, m in zip(rendered_depth, valid_mask) if m]
    valid_gt = [g for g, m in zip(gt_depth, valid_mask) if m]
    
    # Check if there are any valid pixels
    if len(valid_rendered) == 0:
        return 0.0
        
    # Compute L1 loss (commonly used for LiDAR)
    # Source [S1] uses L1 for LiDAR; Source [S4] lists both L1 and MSE
    loss = sum(abs(r - g) for r, g in zip(valid_rendered, valid_gt)) / len(valid_rendered)
    
    return loss
```

**Edge Cases and Pitfalls:**
*   **Sparse Ground Truth:** When using LiDAR, depth maps are sparse. The loss must only be computed over valid pixels to avoid penalizing the network for predicting depth where no prior exists [S1].
*   **Scale Ambiguity:** Monocular depth priors often lack absolute scale. Direct L1/MSE loss assumes the scale is correct. If the scale is wrong, the loss will not converge to the correct geometry [S6].

## Subtopics

### Gradient-Aware Depth Supervision Loss
A variant that adds gradient consistency terms to the standard L1 loss to enforce smoothness and edge preservation in the depth map [S5]. It is chosen when the ground truth depth is noisy or when preserving sharp geometric boundaries is critical [G]. It differs from standard Direct Depth Supervision by penalizing differences in spatial derivatives $\partial_x$ and $\partial_y$ of the inverse depth [S5]. Formula: $\mathcal{L}_{\text{depth}} = \alpha |D_{\text{pred}} - D_{\text{gt}}| + \beta |\partial_x D_{\text{pred}} - \partial_x D_{\text{gt}}| + \beta |\partial_y D_{\text{pred}} - \partial_y D_{\text{gt}}|$, where $D$ is inverse depth, $\alpha=20$, and $\beta=20$ [S5].

### Pairwise Depth Ranking Loss
A variant that supervises depth using relative ranking information from monocular estimators rather than absolute values [S6]. It is chosen when monocular depth estimates are unreliable in absolute scale but consistent in relative ordering [S6]. It differs from standard Direct Depth Supervision by ignoring absolute magnitude errors and focusing on pairwise consistency [S6]. Formula: $\mathcal{L}_{\text{ranking}} = \max(z_{j_k} - z_{i_k}, 0)$ if $r_k \in \{>\}$, else $\max(z_{i_k} - z_{j_k}, 0)$, where $r_k$ is the ranking relationship between pixels $i_k$ and $j_k$ [S6].

## Operating characteristics
*   **Time Complexity:** $O(N_r)$ per batch, where $N_r$ is the number of rays [G].
*   **Memory Complexity:** $O(N_r)$ to store rendered and ground truth depths for the batch [G].
*   **Performance:** Improves geometric accuracy significantly in scenes with available depth priors (LiDAR or stereo) [S1].
*   **Strengths:** Simple to implement; provides strong geometric constraints; works with sparse data (LiDAR) [S1].
*   **Limitations:** Requires accurate ground truth depth; sensitive to scale errors in monocular priors; can struggle with textureless regions if depth prior is also ambiguous [S6].
*   **When to use:** When high-quality sparse depth (LiDAR) or dense stereo depth is available [G].
*   **When not to use:** When only monocular depth is available and scale is unknown (use Pairwise Depth Ranking instead) [S6].

## Background
Direct Depth Supervision was introduced as a standard technique in early depth-supervised NeRF works to leverage LiDAR data for outdoor scene reconstruction [S1]. The method builds on the differentiable volume rendering framework [G].

## Sources
[S1] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S2] [PDF] VolRecon: Volume Rendering of Signed Ray Distance Functions for ..., https://openaccess.thecvf.com/content/CVPR2023/papers/Ren_VolRecon_Volume_Rendering_of_Signed_Ray_Distance_Functions_for_Generalizable_CVPR_2023_paper.pdf, fetched 2026-10-26 (unofficial)
[S3] FIRe: Fast Inverse Rendering Using Directional and Signed Distance Functions, https://www.youtube.com/watch?v=Qj0ymDlRYZs, fetched 2026-10-30
[S4] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
[S5] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
[S6] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
