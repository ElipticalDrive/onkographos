# Augmented Features (Avg, Var, Color)

Also called: Augmented Cost Volume Features, Mean-Variance-Color Augmentation

## Overview
This method augments the volumetric representation in NeRF-based 3D detection by explicitly encoding mean, variance, and color features into the cost volume or feature field [S1]. It addresses insufficient geometric priors in standard NeRF formulations by leveraging statistical moments of the radiance field and low-level color information as explicit geometry cues [S1]. It sets itself apart from sibling methods like [Semantic-NeRF](14889-semantic-nerf.md) by focusing on statistical variance and color intensity rather than semantic class labels or latent descriptors, providing a lightweight geometric prior for detection heads [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images, camera poses, and a base NeRF or cost volume representation [S1].
*   **Outputs:** An augmented feature volume containing mean, variance, and color channels, used to supervise or guide the 3D detection branch [S1].

**Data Structures:**
The method augments the standard feature volume (or cost volume) with three specific channels [S1]:
1.  **Mean Volume ($\mathbf{V}_{avg}$):** The expected value of the radiance/opacity field along the ray [S1].
2.  **Variance Volume ($\mathbf{V}_{var}$):** The variance of the radiance/opacity field along the ray, serving as a geometry prior [S1].
3.  **Color Volume ($\mathbf{V}_{color}$):** The integrated color information along the ray [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each pixel, sample points along the viewing ray [G].
2.  **Feature Prediction:** At each sample point, predict the raw features (e.g., opacity $\sigma$, color $\mathbf{c}$) using the network [G].
3.  **Volume Integration:** Integrate these predictions along the ray to compute the aggregated features [G]:
    *   Compute the **Mean** feature by integrating the weighted sum of features [G].
    *   Compute the **Variance** feature by calculating the second moment minus the square of the first moment, weighted by opacity [G].
    *   Compute the **Color** feature by standard volume rendering of the RGB channels [G].
4.  **Augmentation:** Concatenate or fuse $\mathbf{V}_{avg}$, $\mathbf{V}_{var}$, and $\mathbf{V}_{color}$ into the final feature representation used by the detection head [S1].
5.  **Supervision:** Use these augmented features to supervise the 3D detection task, leveraging the geometric cues from variance and color [S1].

**Formulas:**
Let $w_i = T_i (1 - e^{-\sigma_i \delta_i})$ be the weight for sample $i$, where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\sigma_i$ is the volume density, $\delta_i$ is the distance between samples, and $\mathbf{f}_i$ is the predicted feature vector at sample $i$ [G].
*   **Mean:** $\mathbf{V}_{avg} = \sum_i w_i \mathbf{f}_i$
*   **Variance:** $\mathbf{V}_{var} = \sum_i w_i \mathbf{f}_i^2 - \mathbf{V}_{avg}^2$
*   **Color:** $\mathbf{V}_{color} = \sum_i w_i \mathbf{c}_i$

**Parameters:**
*   Number of samples per ray: Not given in the sources.
*   Weighting scheme: Standard NeRF opacity weighting [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Variance calculation involves subtraction of squared terms, which may suffer from numerical instability if not handled carefully [G].
*   **Boundaries:** The variance feature is zero in empty space, providing a strong prior for object boundaries [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_augmented_features(ray_origins, ray_directions, near, far, network, num_samples):
    """
    Computes mean, variance, and color features for a batch of rays.
    """
    # 1. Sample points along rays
    t_vals = [near + i * (far - near) / (num_samples - 1) for i in range(num_samples)]
    z_vals = [[o + d * t for o, d, t in zip(origin, direction, t_vals)] 
              for origin, direction in zip(ray_origins, ray_directions)]
    
    # 2. Query network for density and features
    sigma_batch, f_batch = network(z_vals)
    
    # 3. Compute weights (standard NeRF opacity weighting)
    results = []
    for sigma, f in zip(sigma_batch, f_batch):
        deltas = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)] + [1e10]
        alpha = [1.0 - math.exp(-s * d) for s, d in zip(sigma, deltas)]
        transmittance = [1.0]
        for a in alpha[:-1]:
            transmittance.append(transmittance[-1] * (1.0 - a + 1e-10))
        weights = [t * a for t, a in zip(transmittance, alpha)]
        
        # 4. Compute Mean
        mean_feat = sum(w * f_i for w, f_i in zip(weights, f))
        
        # 5. Compute Variance (second moment minus squared mean)
        second_moment = sum(w * (f_i ** 2) for w, f_i in zip(weights, f))
        variance_feat = second_moment - mean_feat ** 2
        
        # 6. Compute Color (assuming f contains RGB)
        color_feat = mean_feat
        
        results.append((mean_feat, variance_feat, color_feat))
    return results
```

## Subtopics

### Semantic and Feature Branches
Uses semantic labels and latent features for classification and segmentation [G]. Choose when semantic understanding is required [G]. [Link](12095-semantic-and-feature-branches.md)

### Semantic-NeRF
Encodes semantic class probabilities into the NeRF [G]. Choose for semantic segmentation tasks [G]. [Link](14889-semantic-nerf.md)

### NeRF for Object Segmentation
Focuses on segmenting objects using NeRF [G]. Choose for instance segmentation [G]. [Link](12404-nerf-for-object-segmentation.md)

### NRFF
Uses neural radiance fields for feature fusion [G]. Choose for multi-view feature aggregation [G]. [Link](12072-nrff.md)

### Multi-Space Neural Radiance Field (MS-NeRF)
Uses multiple coordinate spaces [G]. Choose for large-scale scenes [G]. [Link](11707-multi-space-neural-radiance-field-ms-nerf.md)

## Operating characteristics
*   **Time Complexity:** Adds minimal overhead to the standard NeRF rendering process, as mean, variance, and color are computed during the same ray marching loop [G].
*   **Memory Complexity:** Increases memory usage by storing three additional feature channels per ray/sample [G].
*   **Measured Performance:** On the Waymo Open Dataset, the method achieves 50.1 mAP@.25 and 50.1 mAP@.50 with Avg+Var+Color [S1].
*   **Strengths:** Variance features provide strong geometric priors, improving 3D detection accuracy [S1]. Color features add low-level geometric cues [S1].
*   **Limitations:** The ablation table reports Avg=50.1, Avg+Var=49.7, and Avg+Var+Color=50.1 mAP@.25 [S1]. However, the authors state that introducing variance features improves performance significantly—over 0.7 mAP@.25 compared to using only average features [S1]. This contradiction suggests the text may compare against a different baseline or configuration not listed in the table [S1].
*   **When to use:** When 3D object detection performance is critical and geometric priors are needed [S1].
*   **When not to use:** When computational resources are extremely limited and the overhead of computing variance is prohibitive [G].

## Background
The method was introduced in "NeRF-Det: Learning Geometry-Aware Volumetric Representation for Multi-View 3D Object Detection" [S1]. It builds on the observation that standard NeRFs lack explicit geometric priors for detection tasks [S1]. By augmenting the feature volume with mean, variance, and color, the method leverages the statistical properties of the radiance field to improve 3D object detection [S1]. The work demonstrates that variance features act as effective geometry priors, while color features provide additional low-level cues [S1].

## Sources
[S1] NeRF-Det: Learning Geometry-Aware Volumetric Representation for Multi-View 3D Object Detection, https://doi.org/10.1109/iccv51070.2023.02131, fetched 2026-10-30
