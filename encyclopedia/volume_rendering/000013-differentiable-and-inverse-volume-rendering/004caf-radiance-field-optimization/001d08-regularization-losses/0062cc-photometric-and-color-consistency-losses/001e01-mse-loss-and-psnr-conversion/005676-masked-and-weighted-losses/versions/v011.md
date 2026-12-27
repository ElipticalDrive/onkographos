# Masked and Weighted Losses
## Overview
Masked and Weighted Losses apply spatial masks or adaptive weights to photometric losses to handle sensor artifacts, multiscale resolutions, or training progress [S1, S3, S8]. This family solves the problem of noise, bias, and optimization instability introduced by evaluating losses in regions where no valid signal exists or where sensor artifacts distort supervision [G]. What sets this family apart from its siblings, such as [MSE Loss and PSNR Conversion](1651-mse-loss-and-psnr-conversion.md) and [SSIM Metric Calculation](3650-ssim-metric-calculation.md), is the explicit definition of a binary mask or continuous weight map, ensuring that only valid pixels or froxels contribute to the error calculation [G]. For handling empty space and volumetric ROI, see [Masked Volume Metrics](1927-masked-volume-metrics.md).
## Shared principles
The shared mechanism computes a base photometric loss between predicted and ground truth values, then applies a binary mask or continuous weight to exclude invalid regions or scale contributions [G]. For $N$ samples, let $y_i$ be ground truth and $\hat{y}_i$ be predictions [G]. The base loss is $l_i = L_{base}(y_i, \hat{y}_i)$ [G]. A binary mask $M_i \in \{0, 1\}$ or weight $W_i \ge 0$ is applied [G]. The aggregated loss is:
$$ L = \frac{1}{\sum_{i=1}^N M_i} \sum_{i=1}^N M_i \cdot l_i $$
or
$$ L = \frac{1}{\sum_{i=1}^N W_i} \sum_{i=1}^N W_i \cdot l_i $$
Samples where $M_i = 0$ are excluded from the sum and normalization count [G]. If the denominator is zero, the loss is defined as 0.0 to prevent NaN gradients [G]. Common strategies include area scaling for multiscale datasets [S1], saturation masking for raw sensor data [S3], and dynamic weighting that evolves with training progress [S8].
## Subtopics

### [Masked Volume Metrics](1927-masked-volume-metrics.md)
Computes photometric error for volumetric data by restricting evaluation to a Region of Interest (ROI) rather than the entire grid. It sets itself apart from standard MSE by dynamically defining the valid domain based on the union of visible regions in the test scenario and the ground truth. Choose it when evaluating volumetric quality to avoid bias from empty space.

### [Training Loss Computation with Huber and Masking](4765-training-loss-computation-with-huber-and-masking.md)
Computes a photometric training loss for radiance fields by applying a Huber loss to predicted RGB values, masked by ray validity. It differs from plain MSE loss by reducing sensitivity to large errors, and from unmasked loss by excluding invalid rays from the gradient update. Choose it when robustness to outliers is required in radiance field training.

### Area Loss Scaling
Scales the loss of each pixel by the area of its footprint in the original image to ensure low-resolution pixels have comparable influence to high-resolution pixels in multiscale datasets [S1]. For a downsampling factor of $k$, the area factor is $k^2$ (e.g., factor 2 -> area factor 4) [S1].

### Density-based Loss for Shape Addition
A density-based loss for shape addition that is faster but less effective than composite image reconstruction [S2]. It encourages predicted densities to match target densities for edited regions and be unchanged for unedited regions [S2]. Let $y_f = \{(r, \sigma_f)\}$ be rays/densities in the foreground mask and $y_b = \{(r, \sigma_b)\}$ in the background mask, where $\sigma_f$ are densities from the new object and $\sigma_b$ from the original instance [S2]. Let $\sigma_r$ be predicted densities normalized to sum to one [S2]. The loss is:
$$ L_{dens} = \sum_{(r, \sigma_f) \in y_f} (-\sigma_f^T \log \sigma_r) + \sum_{(r, \sigma_b) \in y_b} (-\sigma_b^T \log \sigma_r) $$
[S2].

### Bayer Masking for Loss Supervision
For raw sensor data, renders all three colors for every training ray, then applies a one-hot mask to select the desired output color corresponding to the measured raw pixel for that ray [S3]. A second mask removes a 4-pixel border from all training images to handle saturated pixels often found on edges of iPhone raw images [S3]. Using bilinearly demosaicked raw images for supervision causes distracting color noise artifacts due to broken 'hot' pixels being dispersed to neighboring pixels [S3].

### Edge Loss Regularization
A regularization term added to the training loss to enforce edge detail consistency between the current rendering $I_{Current}$ and the target image $I_{Target}$, alleviating washed-out details caused by noisy 2D-to-3D feature correspondences [S4]. The formula is:
$$ \mathcal{L}_{edge} = \| (I_{Current} * G_{\sigma_1}) - (I_{Target} * G_{\sigma_2}) \|_1 $$
where $*$ denotes convolution and $G_\sigma$ is a Gaussian kernel with standard deviation $\sigma$ [S4]. Parameters: $\sigma_1 = 1.0$ for the current image, $\sigma_2 = 1.6$ for the target image, and weighting factor $\lambda$ is 0 for the first 15% of training, then increased to 50 [S4].

### Mask Loss
Used in surface rendering baselines to enforce foreground/background consistency [S5]. For a camera ray $r(p) = (c, v(p))$ of pixel $p$, sample 100 depths $d$ uniformly between $[d_{min}, d_{max}]$ along the ray, where bounds are determined by the bounding box of the registered SMPL mesh [S5]. Define $P_{in}$ as pixels where ray-intersection with the iso-surface of neural SDF is found and foreground mask value $O_p = 1$ [S5]. Define $P_{out} = P \setminus P_{in}$ as pixels where no ray-intersection is found or $O_p = 0$ [S5]. The loss is:
$$ \mathcal{L}_M = \frac{1}{\alpha |P|} \sum_{p \in P_{out}} \text{BCE}(O_p, S(\alpha, c, v(p))) $$
where $S(\alpha, c, v(p)) = \text{sigmoid}(-\alpha \min_{d \ge 0} f_{\sigma_f}(LBS_{\sigma_\omega}^{-1}(c + d \cdot v(p))))$, $\alpha$ is a learnable scalar parameter, $f_{\sigma_f}$ is the SDF network, and $LBS_{\sigma_\omega}^{-1}$ maps observation space to canonical space [S5]. The weight of $\mathcal{L}_M$ is 3e3 [S5].

### Color Reconstruction Loss
Combines MSE and SSIM terms for color reconstruction [S6]. The formula is:
$$ \mathcal{L}_{color} = \lambda_{MSE} \cdot \text{MSE} + \lambda_{SSIM} \cdot (1 - \text{SSIM}(C, C_{gt})) $$
where $C$ is the rendered image, $C_{gt}$ is the ground-truth camera observation, and $\lambda_{MSE}, \lambda_{SSIM}$ are weighting coefficients [S6]. Note: Source text has a typo '$\lambda_{MSE} \lambda_{MSE}$', interpreted as $\lambda_{MSE} \cdot \text{MSE}$ [S6].

### Nonrigidity Mask Loss
Supervises the predicted nonrigidity mask $M^d$ with the motion mask $M$ using L1 norm:
$$ \mathcal{L}^d_m = \| M^d - M \|_1 $$
[S7].

### Dynamically-weighted Loss
Adaptively adjusts the weight between losses associated with masked and non-masked regions, evolving with the training process to pay more attention to restored masked areas as training progresses [S8]. Let $\mathcal{R}$ be a batch of rays emitting to unmasked regions and $\mathcal{M}$ be a batch of rays emitting to masked regions [S8]. The loss is:
$$ \mathcal{L}_{DW} = (1 - \alpha) \left( \sum_{\mathbf{r} \in \mathcal{R}} \|(\hat{C}(\mathbf{r}) - C(\mathbf{r}))\|_2^2 \right) + \alpha \left( \sum_{\mathbf{r} \in \mathcal{M}} \|(\hat{C}(\mathbf{r}) - C_i(\mathbf{r}))\|_2^2 \right) $$
where $\alpha$ is initialized to zero and increased linearly because mask regions gradually obtain correct information from other views as training progresses [S8].

### Foreground Aware Diffusion Prior Weighting
A weighting mechanism for the diffusion loss that penalizes regions with higher density to strengthen guidance on foreground object regions [S9]. For each rendered image, obtain the bounding box for non-zero density regions [S9]. The weight $W_{i,j}$ is applied to the diffusion loss $\mathcal{L}_{\text{diff}}$:
$$ W_{i,j} = \begin{cases} 2, & \text{if } (i, j) \text{ is inside the bounding box} \\ 1, & \text{otherwise.} \end{cases} $$
[S9].

## Background
Early work on NeRF variants highlighted the importance of handling multiscale data, where area loss scaling ensures low-resolution pixels have comparable influence to high-resolution ones [S1]. The issue of sensor artifacts, particularly in raw images, led to the development of Bayer masking to avoid color noise artifacts from demosaicking [S3]. In the context of image inpainting and restoration, dynamically weighted losses were introduced to gradually shift focus from known regions to masked regions during training [S8]. Further developments include density-based losses for editing radiance fields [S2], edge loss regularization to preserve high-frequency details [S4], and mask losses for surface rendering of articulated humans [S5]. More recent approaches incorporate foreground-aware weighting in diffusion-based lifting methods [S9] and nonrigidity mask losses for dynamic scenes [S7]. These methods collectively address the challenges of noise, saturation, empty space, and structural consistency in inverse volume rendering [G].
## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S3] NeRF in the Dark: High Dynamic Range View Synthesis from Noisy Raw Images, https://doi.org/10.1109/cvpr52688.2022.01571, fetched 2026-10-26
[S4] NeRF Analogies: Example-Based Visual Attribute Transfer for NeRFs, https://doi.org/10.1109/cvpr52733.2024.00444, fetched 2026-10-26
[S5] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S6] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S7] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
[S8] NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields., https://doi.org/10.1109/tnnls.2026.3651302, fetched 2026-10-27
[S9] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
