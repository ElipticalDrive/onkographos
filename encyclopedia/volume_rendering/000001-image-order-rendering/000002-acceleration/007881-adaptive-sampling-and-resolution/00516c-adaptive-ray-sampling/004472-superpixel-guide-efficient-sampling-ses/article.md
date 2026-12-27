# Superpixel-guide Efficient Sampling (SES)
## Overview
Superpixel-guide Efficient Sampling (SES) is a training strategy for neural radiance fields that uses SLIC superpixels as the smallest processing units to guide ray sampling, addressing slow convergence and scattered sampling in high-resolution training by focusing computation on complex regions [S1]. Unlike quadtrees which cause redundant computations and fragmented information due to fixed shapes, superpixels resolve inadequate partitioning issues and reduce computational overhead per instance [S1].
## How it works
**Inputs:** Input RGB images $I$, ground truth images, neural field parameters, and hyperparameters $\beta_0$, $\lambda_{sp}$, $\lambda_{mse}$, $\lambda_{error}$, $\lambda_{std}$, $t$ [S1].
**Outputs:** Optimized neural field parameters and rendered images [S1].

**Data Structures:**
*   **Superpixel Map:** A 2D array mapping each pixel $(u, v)$ to a superpixel ID $i \in L$, where $L$ is the set of all superpixels [S1].
*   **Error Map:** A 2D array storing the rendering error $r_j$ for each pixel $j$ [S1].
*   **Sampling Probability Map:** A 2D array storing the probability $\gamma_K(x)$ for each pixel $x$ [S1].

**Parameters:**
*   $\beta_0$: Weight between RGB image and render error in secondary segmentation. Synthetic datasets: 0.8. Real datasets: 0.65 [S1].
*   $\lambda_{sp}$: Coefficient for superpixel loss. Synthetic datasets: $10^{-6}$. Real datasets: $10^{-4}$ [S1].
*   $\lambda_{mse}$: Coefficient for MSE loss. Typically 1 [S1].
*   $\lambda_{error}, \lambda_{std}$: Coefficients for sampling probabilities. Not given in the sources.
*   $t$: Minimum error threshold to exclude negligible errors. Not given in the sources.

**Steps:**

1.  **Initialization:** Apply the SLIC algorithm $F$ to partition the input RGB image $I$ into superpixels. Let $\ell_i$ be the $i$-th superpixel and $L$ be the collection of all superpixels [S1]:
    $$ \ell_i = F(T_{CIE}(I)), \quad \ell_i \in L $$
    where $T_{CIE}$ transforms the image from RGB to CIE color space [S1].

2.  **Initial Training and Error Recording:** Use random ray sampling for training [S1]. After each training session/iteration, record the rendering error $r_j$ for each sampled pixel $j$ within a superpixel [S1]. Calculate the average error for each superpixel $\ell_i$:
    $$ \ell_{error}^i = \frac{1}{N} \sum_{j \in N} r_j $$
    where $N$ is the set of pixels in superpixel $\ell_i$ [S1].

3.  **Secondary Segmentation (Re-segmentation):** After a training period, identify areas with the largest rendering errors and their adjacent regions [S1]. Use a masked SLIC algorithm to re-segment these specific regions, considering both RGB color and rendering error [S1].
    *   Map the rendering error to the RGB color space by replicating it three times for dimensional requirements, then convert to CIE space [S1].
    *   Calculate the combined feature vector $C_k$ for re-segmentation:
        $$ C_k = \beta_0 T_{CIE}(I) + (1 - \beta_0) T_{CIE}(R) $$
        where $R$ is the portion of render error to be recalculated and $\beta_0$ is the weight [S1].
    *   Perform SLIC segmentation on $C_k$ as input to obtain updated superpixels [S1].

4.  **Guided Sampling Probability Calculation:** Calculate sampling probabilities for pixels to direct ray sampling [S1].
    *   Compute the sampling probability component based on error and standard deviation:
        $$ \ell_{p_i} = \lambda_{error} \cdot \ell_{std\_p}^i + \lambda_{std} \cdot \ell_{error}^i $$
        where $\ell_{std\_p}^i$ is the standard deviation of errors in superpixel $i$, and $t$ is the minimum error threshold used in a clamp function [S1].
    *   Normalize the sampling probability of the rendering error component to lie between 0 and 1 [S1]. Let $m$ be the number of pixels in the current superpixel and $\bar{c}$ denote the average color within the superpixel [S1].
    *   Update the sampling probability $\gamma_K(x)$ for position $x$:
        $$ \gamma_K'(x) = \gamma_K(x) * M(i) $$
        where $M(i)$ is a component of the position encoding function multiplied by the encoding output [S1].

5.  **Ray Sampling and Training:** Regenerate sampled rays according to the probability map [S1]. Accumulate rendering errors during this phase [S1]. Upon completion of training for all rays generated in a single sampling, update the superpixel errors and regenerate sampled rays [S1].

6.  **Loss Computation:** Optimize the neural field parameters using pixel-level Mean Squared Error (MSE) loss $L_{mse}$ and superpixel loss $L_{sp}$ [S1].
    *   Superpixel loss:
        $$ L_{sp} = \ell_{error}^i + 0.001 \cdot \ell_{std\_p}^i $$
        [S1]
    *   Total loss:
        $$ L = \lambda_{mse} \cdot L_{mse} + \lambda_{sp} \cdot L_{sp} $$
        [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ses_training(input_images, ground_truth_images, neural_field, hyperparams):
    beta_0 = hyperparams['beta_0']
    lambda_sp = hyperparams['lambda_sp']
    lambda_mse = hyperparams['lambda_mse']
    lambda_error = hyperparams['lambda_error']
    lambda_std = hyperparams['lambda_std']
    t = hyperparams['t']
    resegment_interval = hyperparams['resegment_interval']

    # Step 1: Initialization
    I_cie = rgb_to_cie(input_images)
    superpixel_map = slic_segment(I_cie)
    pixel_error_map = zeros_like(input_images)
    sampling_prob_map = ones_like(input_images)

    for epoch in range(hyperparams['num_epochs']):
        # Step 2: Initial Training and Error Recording
        rays = random_sample_rays(input_images.shape)
        rendered_images = neural_field.render(rays)
        mse_loss = mean_squared_error(rendered_images, ground_truth_images)

        pixel_error_map = (rendered_images - ground_truth_images) ** 2
        neural_field.backward(lambda_mse * mse_loss)

        # Step 3: Secondary Segmentation
        if epoch % resegment_interval == 0:
            sp_errors = group_mean(pixel_error_map, superpixel_map)
            sp_stds = group_std(pixel_error_map, superpixel_map)
            regions = select_high_error_regions(sp_errors, superpixel_map)
            error_rgb = replicate_channels(pixel_error_map, 3)
            error_cie = rgb_to_cie(error_rgb)
            combined_features = beta_0 * I_cie + (1 - beta_0) * error_cie
            superpixel_map = masked_slic_segment(combined_features, regions)
            pixel_error_map = zeros_like(input_images)

        # Step 4: Guided Sampling Probability Calculation
        sp_errors = group_mean(pixel_error_map, superpixel_map)
        sp_stds = group_std(pixel_error_map, superpixel_map)
        sp_probs = lambda_error * sp_stds + lambda_std * sp_errors
        clamped_probs = clip(sp_probs, t, None)
        normalized_probs = clamped_probs / max(clamped_probs)
        sampling_prob_map = sampling_prob_map * broadcast_superpixel_to_pixels(normalized_probs, superpixel_map)

        # Step 5: Ray Sampling and Training
        rays = probability_sample_rays(sampling_prob_map)
        rendered_images = neural_field.render(rays)
        mse_loss = mean_squared_error(rendered_images, ground_truth_images)

        pixel_error_map = (rendered_images - ground_truth_images) ** 2
        sp_errors = group_mean(pixel_error_map, superpixel_map)
        sp_stds = group_std(pixel_error_map, superpixel_map)

        sp_loss = sp_errors + 0.001 * sp_stds
        total_loss = lambda_mse * mse_loss + lambda_sp * sp_loss
        neural_field.backward(total_loss)

    return neural_field

# Standard operation definitions
def rgb_to_cie(img): return color_transform(img, 'RGB', 'CIE')
def slic_segment(img): return SLIC_algorithm(img)
def zeros_like(img): return numpy.zeros_like(img)
def ones_like(img): return numpy.ones_like(img)
def random_sample_rays(shape): return uniform_random_sampling(shape)
def mean_squared_error(pred, gt): return numpy.mean((pred - gt) ** 2)
def group_mean(err_map, sp_map): return numpy.array([numpy.mean(err_map[sp_map == i]) for i in range(max(sp_map) + 1)])
def group_std(err_map, sp_map): return numpy.array([numpy.std(err_map[sp_map == i]) for i in range(max(sp_map) + 1)])
def select_high_error_regions(errors, sp_map): return mask_high_values(errors, sp_map)
def replicate_channels(err, n): return numpy.stack([err] * n, axis=-1)
def masked_slic_segment(features, mask): return SLIC_algorithm(features, mask=mask)
def clip(arr, t, upper): return numpy.clip(arr, t, upper)
def broadcast_superpixel_to_pixels(sp_probs, sp_map): return sp_probs[sp_map]
def probability_sample_rays(prob_map): return importance_sampling(prob_map)
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Integrated with Instant-NGP and DVGO baselines [S1]. Experiments conducted on a single NVIDIA RTX 4090 GPU [S1]. Improves rendering quality of neural field baselines for high-resolution inputs [S1].
*   **Strengths:** Resolves inadequate partitioning issues caused by structures like quadtrees, reduces computational overhead per instance, and focuses computation on complex regions [S1].
*   **Limitations:** Requires periodic re-segmentation, which adds computational overhead. Performance depends on the choice of hyperparameters $\beta_0$ and $\lambda_{sp}$ [S1].
*   **When to use:** High-resolution NeRF training where convergence is slow and sampling is scattered [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
*   **Origin:** Proposed by Zhongwei Xuan et al. in "Superpixel-based Efficient Sampling for Learning Neural Fields from Large Input" presented at MM '24 (October 28-November 1, 2024, Melbourne, VIC, Australia) [S1].
*   **History and Development:** The method addresses limitations of quadtree-based and color-gradient-based sampling methods, which increase with input scale and face challenges in handling large-scale image blocks [S1]. It utilizes the SLIC algorithm [1] to segment images into superpixels [S1].
*   **Usage:** Integrated with Instant-NGP (using nerf-template/torch-ngp implementation) and DVGO baselines [S1].

## Sources
[S1] Superpixel-based Efficient Sampling for Learning Neural Fields from Large Input, https://doi.org/10.1145/3664647.3681299, fetched 2026-11-08
