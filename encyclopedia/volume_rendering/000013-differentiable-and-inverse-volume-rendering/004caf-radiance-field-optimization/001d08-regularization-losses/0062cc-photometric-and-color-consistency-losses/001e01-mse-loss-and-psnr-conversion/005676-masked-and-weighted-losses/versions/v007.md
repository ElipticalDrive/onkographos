# Masked and Weighted Losses


## Overview
Masked and Weighted Losses restrict error computation to specific regions of interest (ROI) or apply spatial weights to individual pixels or samples [G]. This family solves the problem of performance and quality analysis being skewed by empty regions, invalid rays, or sensor artifacts that provide no meaningful information for the optimization or evaluation [S1, S3]. It sets itself apart from standard metrics by applying validity masks or sensor geometry constraints to ensure that only froxels or pixels containing valid data contribute to the gradient or metric [S3].

## Shared principles
The core mechanism modifies the aggregation step of a base loss function $L$ (typically MSE or L1) by introducing a mask $M$ or weight $W$ [G].

For a set of $N$ samples (pixels, froxels, or ray samples) with predicted values $P_i$ and ground truth values $G_i$, the masked loss is computed as:

$$ L_{masked} = \frac{1}{\sum_{i=1}^{N} M_i} \sum_{i=1}^{N} M_i \cdot L(P_i, G_i) $$

where $M_i \in \{0, 1\}$ is a binary mask indicating whether sample $i$ is included in the computation [G]. If $M_i=0$, the sample is excluded from both the numerator (error sum) and the denominator (count) [G].

For weighted losses, $W_i$ is a non-negative scalar weight:

$$ L_{weighted} = \frac{1}{\sum_{i=1}^{N} W_i} \sum_{i=1}^{N} W_i \cdot L(P_i, G_i) $$

**Key Implementation Details:**
1.  **Validity Guard:** The denominator $\sum M_i$ or $\sum W_i$ must be guarded against zero to prevent division by zero and NaN gradients. If the sum is zero, the loss is typically set to 0.0 [G].
2.  **Mask Generation:** Masks are derived from domain-specific criteria:
    *   **Radiance Threshold:** Excluding regions where both rendered and ground truth values are zero (empty space) [1927-masked-volume-metrics.md].
    *   **Sensor Geometry:** Masking invalid pixels (e.g., Bayer filter channels, saturated borders) [S3].
    *   **Geometric Consistency:** Masking pixels outside a bounding box or where ray-surface intersection fails [S5].
3.  **Weighting Factors:** Weights may be static (e.g., area scaling) or dynamic (e.g., edge-aware weights) [S1, S4].

## Subtopics

### [Masked Volume Metrics](1927-masked-volume-metrics.md)
Computes evaluation metrics (e.g., MSE) in volumetric rendering by excluding empty froxels. It defines the Region of Interest ($ROI_{effective}$) as the union of froxels with non-zero radiance in the rendered scenario and the ground truth. This ensures that only froxels participating in light transport are evaluated, preventing empty regions from skewing the metric with zero-error counts.

### [Training Loss Computation with Huber and Masking](4765-training-loss-computation-with-huber-and-masking.md)
Computes training loss for differentiable volume rendering by applying Huber loss to rendered RGB values, masking invalid rays, and blending ground truth images against a background color. It extends the parent by detailing blending and aggregation steps for RGBD predictions, targeting optimization rather than evaluation.

### Area Loss Scaling
*   **Definition:** Scaling the loss of each pixel by the area of that pixel's footprint in the original image to ensure low-resolution pixels have comparable influence to high-resolution pixels in multiscale datasets [S1].
*   **Step:** For multiscale datasets, calculate the area scaling factor based on the downsampling factor (e.g., factor of 2 -> area factor 4, factor of 4 -> area factor 16) [S1]. Multiply the pixel loss by this factor [S1].

### Density-based Loss for Shape Addition
*   **Definition:** A method for shape addition using a density-based loss which is faster but less effective than composite image reconstruction [S2]. The loss encourages predicted densities to match target densities for edited regions and be unchanged for unedited regions [S2].
*   **Step:** Let $y_f = \{(r, \sigma_f)\}$ be the set of rays and densities in the foreground mask, and $y_b = \{(r, \sigma_b)\}$ be the set of rays and densities in the background mask. $\sigma_f$ are density values of the rays copied from the new object instance, and $\sigma_b$ represent density values of the rays from the original instance [S2]. Let $\sigma_r$ be the densities predicted by the model for ray $r$ [S2]. Densities are normalized to sum to one [S2].
*   **Formula:**
    $$ L_{dens} = \sum_{(r, \sigma_f) \in y_f} (-\sigma_f^T \log \sigma_r) + \sum_{(r, \sigma_b) \in y_b} (-\sigma_b^T \log \sigma_r) $$ [S2].

### Bayer Masking for Loss Supervision
*   **Step:** Render all three colors for every training ray, then apply a one-hot mask to select the desired output color corresponding to the measured raw pixel for that ray. Apply a second mask to remove a 4 pixel border from all training images to handle saturated pixels often found on the edges of iPhone raw images [S3].
*   **Pitfall:** Using bilinearly demosaicked raw images for supervision causes distracting color noise artifacts, particularly in extremely high noise areas, due to broken 'hot' pixels being dispersed to neighboring pixels [S3].

### Edge Loss Regularization
*   **Definition:** A regularization term added to the training loss to enforce edge detail consistency between the current rendering and the target image, alleviating washed-out details caused by noisy 2D-to-3D feature correspondences [S4].
*   **Formula:**
    $$ \mathcal{L}_{edge} = \| (I_{Current} * G_{\sigma_1}) - (I_{Target} * G_{\sigma_2}) \|_1 $$
    where $*$ denotes convolution and $G_\sigma$ is a Gaussian kernel with standard deviation $\sigma$ [S4].
*   **Parameter:** Standard deviation $\sigma_1$ for the current image Gaussian filter is 1.0. Standard deviation $\sigma_2$ for the target image Gaussian filter is 1.6 [S4]. Weighting factor $\lambda$ for the edge loss is 0 for the first 15% of training, then increased to 50 [S4].

### Mask Loss
*   **Step:** For a camera ray $r(p) = (c, v(p))$ of pixel $p$, sample 100 depths $d$ uniformly between $[d_{min}, d_{max}]$ along the ray, where $d_{min}$ and $d_{max}$ are determined by the bounding box of the registered SMPL mesh [S5]. Define $P_{in}$ as the set of pixels for which ray-intersection with the iso-surface of neural SDF is found and the foreground mask value $O_p = 1$ [S5]. Define $P_{out} = P \setminus P_{in}$ as the set of pixels for which no ray-intersection is found or $O_p = 0$ [S5].
*   **Formula:**
    $$ S(\alpha, c, v(p)) = \text{sigmoid}(-\alpha \cdot \min_{d \ge 0} f_{\sigma_f}(LBS_{\sigma_\omega}^{-1}(c + d \cdot v(p)))) $$
    $$ \mathcal{L}_M = \frac{1}{\alpha |P|} \sum_{p \in P_{out}} \text{BCE}(O_p, S(\alpha, c, v(p)))) $$
    where $S$ is the sigmoid of the minimal SDF along the ray, $\alpha$ is the learnable parameter, $c$ is the camera center, $v(p)$ is the viewing direction, $f_{\sigma_f}$ is the SDF network, and $LBS_{\sigma_\omega}^{-1}$ maps observation space to canonical space [S5].
*   **Parameter:** $\alpha$: a learnable scalar parameter used in the sigmoid function for mask loss. Weight of $\mathcal{L}_M$: 3e3, added to Eq. (A.1) for the surface rendering baseline [S5].

### Color Reconstruction Loss
*   **Formula:**
    $$ \mathcal{L}_{color} = \lambda_{\text{MSE}} \cdot \text{MSE} + \lambda_{\text{SSIM}} \cdot (1 - \text{SSIM}(C, C_{gt})) $$
    where $C$ is the rendered image, $C_{gt}$ is the ground-truth camera observation, and $\lambda_{\text{MSE}}, \lambda_{\text{SSIM}}$ are weighting coefficients [S6]. (Note: Source [S6] contains a typo in the original text writing $\lambda_{\text{MSE}} \lambda_{\text{MSE}}$, interpreted here as $\lambda_{\text{MSE}} \cdot \text{MSE}$).
*   **Parameter:** $\lambda_{\text{MSE}}$: Weight for the Mean Squared Error term. $\lambda_{\text{SSIM}}$: Weight for the Structural Similarity term [S6].

### Nonrigidity Mask Loss
*   **Formula:**
    $$ \mathcal{L}^d_m = \| \mathbf{M}^d - \mathbf{M} \|_1 $$
    where $\mathbf{M}^d$ is the predicted nonrigidity mask and $\mathbf{M}$ is the motion mask [S7].

## Background
Mip-NeRF introduced area-based weighting to handle multiscale datasets, ensuring that downsampled pixels contribute appropriately to the loss [S1]. RawNeRF utilized Bayer masking to supervise training on raw sensor data, avoiding artifacts from demosaicking [S3]. Subsequent works like NeRF Analogies introduced edge-aware regularization to preserve high-frequency details [S4], while ARAH employed mask loss for human avatar reconstruction [S5].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S3] NeRF in the Dark: High Dynamic Range View Synthesis from Noisy Raw Images, https://doi.org/10.1109/cvpr52688.2022.01571, fetched 2026-10-26
[S4] NeRF Analogies: Example-Based Visual Attribute Transfer for NeRFs, https://doi.org/10.1109/cvpr52733.2024.00444, fetched 2026-10-26
[S5] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S6] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S7] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
