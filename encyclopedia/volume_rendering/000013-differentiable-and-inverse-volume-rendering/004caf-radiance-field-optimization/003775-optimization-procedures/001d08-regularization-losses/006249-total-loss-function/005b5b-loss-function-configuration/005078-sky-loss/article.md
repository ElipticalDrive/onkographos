# Sky Loss
## Overview
Sky Loss is a regularization term used in differentiable volume rendering to prevent the invalid allocation of sparse voxels in unbounded free space [S2]. It isolates the sky region and enforces maximum global ray transmittance, ensuring that background color generation is routed exclusively through a 2D environment map rather than learned 3D primitives [S2]. It differs from standard photometric losses by targeting the transmittance or accumulated weight field specifically in sky-masked pixels to suppress background noise [S2].
## How it works
The method operates by identifying pixels corresponding to the sky and penalizing any residual density or occupancy that prevents rays from passing through to the background environment map [S2].
### Inputs and Outputs
*   **Inputs**:
    *   `batch['sky']`: A binary indicator tensor where 1 denotes sky pixels and 0 denotes non-sky pixels [S1, unofficial].
    *   `density_field_weights` or `occupancy_field_weights`: The accumulated weights along rays from the volume renderer [S1, unofficial].
    *   `T_final`: The residual transmittance accumulated at the terminal boundary of the composition pass [S2].
    *   `M_sky`: A binary mask derived from zero-depth LiDAR boundaries [S2].
*   **Outputs**:
    *   `sky_loss`: A scalar loss value [S1, unofficial].
### Data Structures
*   **Sky Label**: A tensor of shape matching the image batch, containing float values derived from `1.0 - batch['sky']` [S1, unofficial].
*   **Mask**: A binary tensor isolating the sky region [S2].
### Steps
1.  **Compute Sky Label**: Convert `batch['sky']` to float, move to the computation device, and compute `sky_label = 1.0 - sky_label` [S1, unofficial].
2.  **Sum Weights**: Sum the field weights along the ray dimension (`dim=1`) [S1, unofficial].
3.  **Clip Weights**: Clip the summed weights to the range $[10^{-3}, 1 - 10^{-3}]$ to prevent gradient vanishing or explosion at boundaries [S1, unofficial].
4.  **Compute Loss**:
    *   **For Density/Occupancy Fields (SDFStudio variant)**: Compute the Binary Cross Entropy (BCE) between the clipped sum of weights and `sky_label`, then multiply the result by a coefficient of 0.01 [S1, unofficial].
    *   **For Transmittance Fields (DrivingVoxels variant)**: Compute the Mean Squared Error (MSE) between the final transmittance $T_{\text{final}}$ and 1.0 for all pixels in the sky mask [S2].
### Formulas
**SDFStudio Variant (BCE-based):**
$$ \mathcal{L}_{\text{sky}} = 0.01 \cdot \text{BCE}(\text{clip}(\sum w, 10^{-3}, 1-10^{-3}), \text{sky\_label}) $$
Where $w$ are the field weights [S1, unofficial].
**DrivingVoxels Variant (MSE-based):**
$$ \mathcal{L}_{\text{sky}} = \frac{1}{|\mathcal{M}_{\text{sky}}|} \sum_{i \in \mathcal{M}_{\text{sky}}} (T_{\text{final}, i} - 1)^2 $$
Where $\mathcal{M}_{\text{sky}}$ is the set of pixels in the sky mask and $T_{\text{final}}$ is the residual transmittance [S2].
### Parameters
*   **Weight Coefficient**: 0.01 (for SDFStudio variant) [S1, unofficial].
*   **Clip Range**: $[10^{-3}, 1 - 10^{-3}]$ [S1, unofficial].
### Edge Cases and Pitfalls
*   **Background Primitives**: Background primitives in the sky dome are completely penalized to ensure background color generation is routed exclusively through the 2D environment map [S2].
*   **Mask Derivation**: The sky mask $\mathcal{M}_{\text{sky}}$ must be derived from zero-depth LiDAR boundaries to accurately isolate unbounded free space [S2].
### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_sky_loss_sdfstudio(batch_sky, field_weights, device="cpu"):
    """
    Computes Sky Loss for SDFStudio-style density/occupancy fields.
    """
    # Step 1: Compute sky label
    # batch_sky is 1 for sky, 0 for non-sky
    sky_label = (1.0 - batch_sky.float().to(device))
    
    # Step 2: Sum weights along ray dimension (dim=1)
    sum_weights = torch.sum(field_weights, dim=1)
    
    # Step 3: Clip weights to [1e-3, 1-1e-3]
    clipped_weights = torch.clamp(sum_weights, min=1e-3, max=1-1e-3)
    
    # Step 4: Compute BCE loss manually
    # BCE formula: -[y*log(p) + (1-y)*log(1-p)]
    bce_loss = -(sky_label * torch.log(clipped_weights) + (1 - sky_label) * torch.log(1 - clipped_weights))
    bce_loss = torch.mean(bce_loss)
    
    # Step 5: Scale by coefficient
    sky_loss = bce_loss * 0.01
    
    return sky_loss

def compute_sky_loss_drivingvoxels(T_final, M_sky):
    """
    Computes Sky Loss for DrivingVoxels-style transmittance fields.
    """
    # M_sky is a binary mask (1.0 for sky pixels, 0.0 otherwise)
    # T_final is the residual transmittance tensor
    
    # Select pixels in the sky mask
    sky_pixels_T_final = T_final[M_sky.bool()]
    
    # Compute MSE against 1.0
    if sky_pixels_T_final.numel() == 0:
        return torch.tensor(0.0, device=T_final.device)
        
    mse_loss = torch.mean((sky_pixels_T_final - 1.0) ** 2)
    
    return mse_loss
```
## Subtopics

### Sky Transmittance Mask Loss
A specific implementation of Sky Loss used in DrivingVoxels [S2]. It uses a Mean Squared Error objective on the final transmittance $T_{\text{final}}$ rather than Binary Cross Entropy on weights [S2]. It relies on a binary mask $\mathcal{M}_{\text{sky}}$ derived from zero-depth LiDAR boundaries [S2]. It is chosen when using sparse voxel rasterization in unbounded driving scenes to prevent invalid voxel allocation in free space [S2].

### Free-Flight Background Distribution
A method for stochastically deciding whether to use a position as the background surface based on its occupancy value during ray traversal, reflecting the concept of free-flight distance [S3]. The aggregated local loss for the $i$-th candidate is $\mathcal{L}(\mathbf{p}_i) = \left( \prod_{j=1}^{i-1} (1 - \alpha_{\mathbf{p}_j}) \right) \alpha_{\mathbf{p}_i} \ell(L_{\mathbf{p}_i})$, where the product term represents the transmittance through previous candidates [S3].

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of pixels in the sky mask [S2]. The operation is element-wise and parallelizable on GPU [G].
*   **Memory Complexity**: $O(N)$ to store the sky mask and intermediate transmittance/weight tensors [G].
*   **Strengths**: Effectively suppresses background noise and prevents the network from learning incorrect 3D structures in the sky region [S2].
*   **Limitations**: Requires accurate sky masks (from LiDAR or other sensors). If the mask is inaccurate, it may penalize valid foreground geometry or fail to suppress background noise [G].
*   **When to use**: In unbounded scenes where a 2D environment map is used for background rendering and 3D primitives should not contribute to the sky region [S2].
## Background
Isolating sky regions for regularization is used in differentiable volume rendering for autonomous driving [S2]. The SDFStudio variant [S1, unofficial] applies a binary cross-entropy loss on density or occupancy weights. The DrivingVoxels variant [S2] introduces a mean-squared-error loss on transmittance to handle sparse voxel allocation in unbounded free space.
## Sources
[S1] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S2] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S3] Radiance Surfaces: Optimizing Surface Representations with a 5D Radiance Field Loss, https://doi.org/10.1145/3721238.3730713, fetched 2026-10-26
