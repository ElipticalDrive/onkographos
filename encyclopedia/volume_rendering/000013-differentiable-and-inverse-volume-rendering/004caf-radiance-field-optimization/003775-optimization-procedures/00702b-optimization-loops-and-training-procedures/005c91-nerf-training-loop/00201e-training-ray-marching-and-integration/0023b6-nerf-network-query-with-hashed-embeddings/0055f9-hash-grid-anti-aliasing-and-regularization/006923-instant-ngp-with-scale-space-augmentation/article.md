# Instant-NGP with Scale-Space Augmentation

Also called: Instant-NGP adapted NeRF, NeRF with Instant-NGP extensions and scale-space augmentation, NeRF2Real NeRF

## Overview
This method adapts the Instant-NGP architecture for robust, high-fidelity reconstruction from short, unstructured mobile videos, specifically targeting sim2real transfer pipelines where accurate contact geometry is required. It distinguishes itself from standard Instant-NGP by integrating a scale-space augmentation technique that injects Gaussian blur variance as an explicit MLP input, thereby enabling the network to interpolate samples in scale-space and significantly improving reconstruction quality at lower resolutions. Unlike [Simple-ZipNeRF](7424-simple-zipnerf.md), which focuses on memory compression via zippering, this method prioritizes geometric compactness and anti-aliasing through distortion loss and scale-space interpolation.

## How it works
The method constructs a Neural Radiance Field optimized for fast rendering and compact geometry. It builds on [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md) by replacing dense grids with multi-scale spatial hash grids and modifying the MLP decoder to accept scale-space information.

### Inputs and Outputs
*   **Inputs:**
    *   A short video (~5-6 minutes) captured with a mobile camera (e.g., Google Pixel 6 rear camera).
    *   Camera intrinsics and extrinsics estimated via Structure-from-Motion (SfM).
    *   $N \approx 1000$ keyframes extracted from the video.
    *   Video resolution $\ge 1080p$ is recommended for better localization and reconstruction [S1].
*   **Outputs:**
    *   A trained NeRF model capable of novel view synthesis and collision mesh extraction.
    *   Rendering speed of approximately 6ms per frame on a V100 GPU [S1].

### Data Structures
The core data structure is the multi-scale spatial hash grid, inherited from the parent method.
*   **Hash Grid:** A collection of $L$ resolution levels. For each level $\ell$, a hash table of size $T$ stores feature vectors.
*   **Feature Vector:** Retrieved via hashing voxel vertices and trilinear interpolation.
*   **MLP Input:** The concatenated features from all levels are passed to the MLP. Additionally, a scalar value $\Sigma$ representing the scale-space variance is concatenated or appended as an extra input to the final MLP layer [S1].

### Numbered Steps
1.  **Data Capture:** Capture a short video of the static scene using an off-the-shelf mobile camera. Ensure slow, even camera movement to reduce motion blur and minimize drastic viewpoint changes. Set white balance and brightness to fixed values [S1].
2.  **Localization:** Extract $N \approx 1000$ keyframes from the video. Use COLMAP to estimate camera intrinsics and keyframe extrinsics [S1].
3.  **Network Architecture Setup:**
    *   Implement a multi-scale spatial hash grid approach for $O(1)$ lookup [S1].
    *   Use a separate "proposal" network for sampling [S1].
    *   Configure the MLP decoder with Swish activations instead of ReLU [S1].
    *   Add Layer Normalization before the final MLP layer [S1].
    *   Optimize for separate specular and diffuse color components to improve reconstructed geometry [S1].
4.  **Scale-Space Augmentation (Training):**
    *   For each training sample, compute a base sample variance $\Sigma_{\text{sample}}$.
    *   Randomly sample a Gaussian blur variance $\sigma_{\text{blur}}$ from the range $[\sigma_{\min}, \sigma_{\max}]$ [S1].
    *   Compute the scale-space variance $\Sigma$ using the formula below.
    *   Provide $\Sigma$ as an extra input to the final MLP [S1].
5.  **Loss Function:**
    *   Apply a distortion loss to encourage compact representations [S1].
    *   Use a standard image reconstruction loss (e.g., MSE or LPIPS) on the rendered colors [S1].
6.  **Optimization:** Train the NeRF on the image-pose dataset. The method supports space squashing formulations for large capture areas [S1].

### Formulas
The scale-space variance $\Sigma$ is computed as [S1]:

$$
\Sigma = \Sigma_{\text{sample}} \times (1 + (\sigma_{\text{blur}} - \sigma_{\min}))
$$

Where:
*   $\Sigma$: The scale-space variance injected as an extra MLP input.
*   $\Sigma_{\text{sample}}$: The base sample variance.
*   $\sigma_{\text{blur}}$: The random Gaussian blur variance sampled from $[\sigma_{\min}, \sigma_{\max}]$.
*   $\sigma_{\min}$: The minimum blur variance.

### Parameters
*   $\sigma_{\text{blur}} \in [\sigma_{\min}, \sigma_{\max}]$: Random variance for Gaussian blur augmentation [S1].
*   $N \approx 1000$: Number of keyframes [S1].
*   Video Resolution: $\ge 1080p$ [S1].

### Pseudocode
The following pseudocode illustrates the training step for a single ray, including the scale-space augmentation.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scale_space_augmentation(sigma_sample, sigma_min, sigma_max):
    """
    Computes the scale-space variance Sigma for a given sample.
    
    Args:
        sigma_sample (float): Base sample variance.
        sigma_min (float): Minimum blur variance.
        sigma_max (float): Maximum blur variance.
        
    Returns:
        float: The computed scale-space variance Sigma.
    """
    # Sample a random blur variance within the specified range
    sigma_blur = random.uniform(sigma_min, sigma_max)
    
    # Compute Sigma according to the formula in [S1]
    sigma = sigma_sample * (1.0 + (sigma_blur - sigma_min))
    
    return sigma

def query_hash_grid_and_mlp(ray_origin, ray_direction, hash_grids, proposal_network, mlp, sigma_min, sigma_max):
    """
    Queries the hash grid and MLP for a single ray, applying scale-space augmentation.
    
    Args:
        ray_origin (vec3): Origin of the ray.
        ray_direction (vec3): Direction of the ray.
        hash_grids (list): List of hash grids for each resolution level.
        proposal_network (MLP): Proposal network for sampling.
        mlp (MLP): Final MLP decoder.
        sigma_min (float): Minimum blur variance.
        sigma_max (float): Maximum blur variance.
        
    Returns:
        tuple: (color, density, sigma)
    """
    # 1. Sample points along the ray using the proposal network
    # This step is inherited from the parent method and Instant-NGP
    points = proposal_network.sample(ray_origin, ray_direction)
    
    # 2. Encode points using multi-scale hash grids
    # This step is inherited from the parent method
    features = []
    for level in hash_grids:
        # Hash the voxel vertices and interpolate features
        level_features = level.query(points)
        features.append(level_features)
    
    # Concatenate features from all levels
    concatenated_features = concatenate(features, axis=-1)
    
    # 3. Compute scale-space variance for each sample
    # Note: sigma_sample is typically derived from the sampling distribution
    # For simplicity, assume sigma_sample is a function of the sample position or fixed
    sigma_sample = compute_base_variance(points)
    
    # Apply scale-space augmentation
    sigma = scale_space_augmentation(sigma_sample, sigma_min, sigma_max)
    
    # 4. Pass features and sigma to the MLP
    # The MLP expects concatenated features and the scalar sigma
    # The MLP architecture includes Swish activations and Layer Normalization before the final layer [S1]
    output = mlp(concatenated_features, sigma)
    
    # 5. Decode output to color and density
    # The MLP outputs separate specular and diffuse components [S1]
    diffuse_color = output.diffuse_color
    specular_color = output.specular_color
    density = output.density
    
    # Combine colors (e.g., sum or weighted average)
    color = diffuse_color + specular_color
    
    return color, density, sigma

def compute_base_variance(points):
    """
    Computes the base sample variance for the given points.
    This is a placeholder for the specific variance calculation used in the sampling strategy.
    In the context of [S1], this relates to the normal distribution sampling for volume averaging.
    """
    # Not given in the sources. Typically, this might be related to the step size or a fixed constant.
    # For implementation, this should be defined based on the specific sampling distribution.
    return 1.0
```

### Edge Cases and Pitfalls
*   **Motion Blur:** Capturing video with fast or erratic camera movement can introduce motion blur, degrading reconstruction quality. The method requires slow, even movement [S1].
*   **Lighting Consistency:** Variable lighting (e.g., auto white balance) can confuse the model. Fixed white balance and brightness are required [S1].
*   **Resolution:** Low-resolution videos (<1080p) may lead to poorer localization and reconstruction results [S1].
*   **Precision:** The scale-space augmentation relies on accurate computation of $\Sigma$. Ensure floating-point precision is maintained during the calculation of $\sigma_{\text{blur}}$ and $\Sigma$ [S1].

## Operating characteristics
*   **Time Complexity:** The multi-scale spatial hash grid approach provides $O(1)$ lookup time, offering a significant speedup (order of magnitude) compared to dense grids [S1].
*   **Memory Complexity:** The hash grid structure is more memory-efficient than dense grids, allowing for compact geometry representation [S1].
*   **Performance:** Rendering speed is approximately 6ms per frame on a V100 GPU [S1].
*   **Quality:** Scale-space augmentation improves reconstruction quality, increasing average PSNR from ~31.5 to ~35.4 on held-out images [S1].
*   **Strengths:** Fast rendering, compact geometry, robust reconstruction from short mobile videos, improved low-resolution quality via scale-space interpolation.
*   **Limitations:** Requires careful video capture (slow movement, fixed lighting), relies on SfM for localization, may struggle with highly dynamic scenes.
*   **When to Use:** Sim2real transfer pipelines, mobile video capture, scenarios requiring fast rendering and accurate contact geometry.
*   **When Not to Use:** Highly dynamic scenes, scenes with significant lighting changes, scenarios where high-resolution capture is not feasible.

## Background
The method originates from the NeRF2Real pipeline, presented in 2023 [S1]. It was developed to apply sim2real approaches to "in the wild" scenes using realistic visuals and policies relying on active perception using RGB cameras. The system allows for the recreation of scenes in a physics simulator using data from generic mobile phones. The core innovation is the adaptation of Instant-NGP's speed and compactness with scale-space augmentation to handle the challenges of mobile video capture and the need for accurate collision geometry in simulation.

## Sources
[S1] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29
