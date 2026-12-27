# Instant-NGP with Scale-Space Augmentation

Also called: Instant-NGP adapted NeRF, NeRF with Instant-NGP extensions and scale-space augmentation, NeRF2Real NeRF

## Overview
This method adapts the Instant-NGP architecture for robust reconstruction from short mobile videos, targeting sim2real transfer pipelines where accurate contact geometry is required [S1]. It distinguishes itself from standard Instant-NGP by integrating a scale-space augmentation technique that injects Gaussian blur variance as an explicit MLP input, enabling the network to interpolate samples in scale-space and improving reconstruction quality at lower resolutions [S1].

## How it works
The method constructs a Neural Radiance Field optimized for fast rendering and compact geometry [S1]. It builds on [Hash-grid anti-aliasing and regularization](15594-hash-grid-anti-aliasing-and-regularization.md) by replacing dense grids with multi-scale spatial hash grids and modifying the MLP decoder to accept scale-space information [S1].

### Inputs and Outputs
*   **Inputs:**
    *   A short video (~5–6 minutes) captured with an off-the-shelf mobile camera (e.g., Google Pixel 6 rear camera) [S1].
    *   Camera intrinsics and extrinsics estimated via Structure-from-Motion (SfM) using COLMAP [S1].
    *   $N \approx 1000$ keyframes extracted from the video [S1].
    *   Video resolution $\ge 1080p$ for better localization and reconstruction [S1].
*   **Outputs:**
    *   A trained NeRF model capable of novel view synthesis and collision mesh extraction [S1].
    *   Rendering speed of approximately 6ms per frame on a V100 GPU [S1].

### Data Structures
The core data structure is the multi-scale spatial hash grid, inherited from the parent method [S1].
*   **Hash Grid:** A collection of $L$ resolution levels [S1]. For each level $\ell$, a hash table of size $T$ stores feature vectors [S1].
*   **Feature Vector:** Retrieved via hashing voxel vertices and trilinear interpolation [G].
*   **MLP Input:** The concatenated features from all levels are passed to the MLP [G]. Additionally, a scalar value $\Sigma$ representing the scale-space variance is appended as an extra input to the final MLP layer [S1].

### Numbered Steps
1.  **Data Capture:** Capture a short video (~5–6 minutes) of the static scene using an off-the-shelf mobile camera [S1]. Ensure slow, even camera movement to reduce motion blur and minimize drastic viewpoint changes [S1]. Set white balance and brightness to fixed values [S1].
2.  **Localization:** Extract $N \approx 1000$ keyframes from the video [S1]. Use COLMAP to estimate camera intrinsics and keyframe extrinsics [S1].
3.  **Network Architecture Setup:** Implement a multi-scale spatial hash grid approach for $O(1)$ lookup [S1]. Use a separate "proposal" network for sampling [S1]. Configure the MLP decoder with Swish activations instead of ReLU [S1]. Add Layer Normalization before the final MLP layer [S1]. Optimize for separate specular and diffuse color components to improve reconstructed geometry [S1].
4.  **Scale-Space Augmentation (Training):** For each training sample, compute a base sample variance $\Sigma_{\text{sample}}$ [G]. Randomly sample a Gaussian blur variance $\sigma_{\text{blur}}$ from the range $[\sigma_{\min}, \sigma_{\max}]$ [S1]. Compute the scale-space variance $\Sigma$ using the formula below [S1]. Provide $\Sigma$ as an extra input to the final MLP [S1].
5.  **Loss Function:** Apply a distortion loss to encourage compact representations [S1]. Use a standard image reconstruction loss on the rendered colors [S1].
6.  **Optimization:** Train the NeRF on the image-pose dataset [S1]. The method supports space squashing formulations for large capture areas [S1].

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
The following pseudocode illustrates the training step for a single ray, including the scale-space augmentation [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def uniform_sampler(low, high):
    """Returns a random float in [low, high]."""
    return random.random() * (high - low) + low

def concatenate_tensors(tensors, axis=-1):
    """Concatenates a list of 1D feature tensors along the specified axis."""
    # Standard tensor concatenation operation
    return sum(tensors, [])

def compute_scale_space_variance(sigma_sample, sigma_min, sigma_max):
    """Computes the scale-space variance Sigma for a given sample."""
    sigma_blur = uniform_sampler(sigma_min, sigma_max)
    return sigma_sample * (1.0 + (sigma_blur - sigma_min))

def query_hash_grid_and_mlp(ray_origin, ray_direction, hash_grids, proposal_network, mlp, sigma_min, sigma_max):
    """
    Queries the hash grid and MLP for a single ray, applying scale-space augmentation.
    Returns (color, density, sigma).
    """
    # 1. Sample points along the ray using the proposal network
    points = proposal_network.sample(ray_origin, ray_direction)

    # 2. Encode points using multi-scale hash grids
    features = []
    for level in hash_grids:
        level_features = level.query(points)
        features.append(level_features)

    # Concatenate features from all levels
    concatenated_features = concatenate_tensors(features, axis=-1)

    # 3. Compute base sample variance (derived from sampling distribution/step size)
    sigma_sample = compute_base_variance(points)

    # Apply scale-space augmentation
    sigma = compute_scale_space_variance(sigma_sample, sigma_min, sigma_max)

    # 4. Pass features and sigma to the MLP
    # The MLP expects concatenated features and the scalar sigma
    # The MLP architecture includes Swish activations and Layer Normalization before the final layer [S1]
    output = mlp(concatenated_features, sigma)

    # 5. Decode output to color and density
    # The MLP outputs separate specular and diffuse components [S1]
    diffuse_color = output.diffuse_color
    specular_color = output.specular_color
    density = output.density

    # Combine colors
    color = diffuse_color + specular_color

    return color, density, sigma

def compute_base_variance(points):
    """
    Computes the base sample variance for the given points.
    Not given in the sources. Typically derived from the step size or a fixed constant.
    """
    return 1.0
```

### Edge Cases and Pitfalls
*   **Motion Blur:** Capturing video with fast or erratic camera movement can introduce motion blur, degrading reconstruction quality [S1]. The method requires slow, even movement [S1].
*   **Lighting Consistency:** Variable lighting (e.g., auto white balance) can confuse the model [S1]. Fixed white balance and brightness are required [S1].
*   **Resolution:** Low-resolution videos (<1080p) may lead to poorer localization and reconstruction results [S1].

## Operating characteristics
*   **Time Complexity:** The multi-scale spatial hash grid approach provides $O(1)$ lookup time, offering a significant speedup (order of magnitude) compared to dense grids [S1].
*   **Memory Complexity:** The hash grid structure is more memory-efficient than dense grids, allowing for compact geometry representation [S1].
*   **Performance:** Rendering speed is approximately 6ms per frame on a V100 GPU [S1].
*   **Quality:** Scale-space augmentation improves reconstruction quality, increasing average PSNR from ~31.5 to ~35.4 on held-out images [S1].
*   **Strengths:** Fast rendering, compact geometry, robust reconstruction from short mobile videos, improved low-resolution quality via scale-space interpolation [S1].
*   **Limitations:** Requires careful video capture (slow movement, fixed lighting), relies on SfM for localization, may struggle with highly dynamic scenes [S1].
*   **When to Use:** Sim2real transfer pipelines, mobile video capture, scenarios requiring fast rendering and accurate contact geometry [S1].
*   **When Not to Use:** Highly dynamic scenes, scenes with significant lighting changes, scenarios where high-resolution capture is not feasible [S1].

## Background
The method originates from the NeRF2Real pipeline, presented in 2023 [S1]. It was developed to apply sim2real approaches to "in the wild" scenes using realistic visuals and policies relying on active perception using RGB cameras [S1]. The system allows for the recreation of scenes in a physics simulator using data from generic mobile phones [S1]. The core innovation is the adaptation of Instant-NGP's speed and compactness with scale-space augmentation to handle the challenges of mobile video capture and the need for accurate collision geometry in simulation [S1].

## Sources
[S1] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29
