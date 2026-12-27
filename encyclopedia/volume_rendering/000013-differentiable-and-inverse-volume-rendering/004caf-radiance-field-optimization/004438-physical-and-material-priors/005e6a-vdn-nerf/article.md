# VDN-NeRF

Also called: Ours, View-Dependence Normalization, View-Dependence Normalization NeRF

## Overview
VDN-NeRF is a method for training neural radiance fields (NeRFs) to achieve high-quality geometric reconstruction under non-Lambertian surface conditions and dynamic lighting [S2]. It resolves the shape-radiance ambiguity by normalizing view-dependent radiance variations through self-distillation of invariant features encoded within the NeRF itself, rather than explicitly modeling complex physical factors [S2]. Unlike methods that require scene-specific tuning of view-dependent capacity, VDN-NeRF aligns the view-dependence level across different scenes, allowing a single optimal network capacity to ensure good view synthesis and geometric accuracy [S2].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of posed 2D images $I_k$ of a scene, camera poses, and optionally foreground masks $M_k$ [S2].
*   **Outputs:** A trained Signed Distance Function (SDF) network $f$, a radiance function $c$, a feature function $F$, and a distillation network $\psi$ [S2]. The final output is a reconstructed 3D geometry (mesh) and synthesized views [S2].

**Data Structures and Network Architectures**
1.  **SDF Network $f$:** Maps 3D coordinates $p \in \mathbb{R}^3$ to a scalar SDF value $f(p)$ [S2].
2.  **Radiance Function $c$:** A 4-layer Multi-Layer Perceptron (MLP) with a hidden dimension of 256. It maps coordinate $p$ and viewing direction $v \in S^2$ to an RGB color value $c(p, v) \in \mathbb{R}^3$ [S2].
3.  **Feature Function $F$:** A 4-layer MLP with a hidden dimension of 256, parallel to $c$. It maps coordinate $p$ and viewing direction $v$ to a feature vector $F(p, v)$ [S2].
4.  **Distillation Network $\psi$:** A depth prediction network based on WaveletMonodepth with a DenseNet161 backbone [S2]. It takes a rendered image $I_{kr}$ and predicts rendered depth $\hat{d}_{rk} = \psi(I_{kr})$ [S2]. The network is structured in layers; $\psi^l(I_{kr})$ denotes the feature map from the $l$-th layer [S2].

**Volume Rendering Formulas**
The density $\rho(t)$ along a ray parameterized by $t$ is derived from the SDF $f(p(t))$ and a scaling factor $\Phi_s$:
$$ \rho(t) = \max\left( \frac{s}{\Phi_s(f(p(t)))} \frac{-d}{dt}(f(p(t))), 0 \right) $$
where $s$ is a scaling constant [S2].

The accumulated transmittance $T(t)$ is:
$$ T(t) = \exp\left( -\int_0^t \rho(\tau) d\tau \right) $$

The weight function $w(t)$ for volume rendering is:
$$ w(t) = T(t)\rho(t) $$

The rendered color $C(o, v)$ for a ray origin $o$ and direction $v$ is:
$$ C(o, v) = \int_0^{+\infty} w(t) c(p(t), v) dt $$

The rendered feature $\Psi(o, v)$ is:
$$ \Psi(o, v) = \int_0^{+\infty} w(t) F(p(t), v) dt $$

**Algorithm Steps**
1.  **Initialize Networks:** Initialize $f$, $c$, and $F$ as 4-layer MLPs (hidden dim 256). Initialize $\psi$ using WaveletMonodepth with a DenseNet161 backbone [S2].
2.  **Pretrain Distillation Network:** Pretrain $\psi$ on in-domain data (distinct from training/test scenes) for a few epochs to ensure efficient convergence [S2].
3.  **Sample Rays:** For each training image $I_k$, sample rays and points $p(t)$ along them using hierarchical sampling [S2].
4.  **Forward Pass:**
    *   Compute SDF values $f(p(t))$ and gradients $\nabla f(p(t))$ [S2].
    *   Compute density $\rho(t)$ using the SDF formula [S2].
    *   Compute weights $w(t)$ [S2].
    *   Compute color $c(p(t), v)$ and feature $F(p(t), v)$ [S2].
    *   Render color $C(o, v)$ and feature $\Psi(o, v)$ via volume rendering integration [S2].
    *   Render the image $I_{kr}$ from the current network state [S2].
    *   Pass the rendered image $I_{kr}$ through the distillation network $\psi$ to get depth prediction $\hat{d}_{rk}$ and feature map $\psi^l(I_{kr})$ [S2].
5.  **Normalize Features:** Normalize the feature map $\psi^l(I_{kr})$ to obtain $\bar{\psi}^l(I_{kr})$. The normalization step dilutes color variation with the view-invariant signal from the depth predictor [S2]. *Note: The exact mathematical formula for $\bar{\psi}^l$ is not specified in the sources, but it is described as the "normalized feature" from the $l$-th layer [S2].*
6.  **Compute Losses:**
    *   **Color Loss ($L_{color}$):** L1 loss between rendered image and ground truth $I_k$. If mask $M_k$ is available, apply mask weighting:
        $$ L_{color} = \frac{1}{n} \sum_{i=1}^n \| C(o_i, v_i) - I_{k,i} \|_1 \cdot M_{k,i} $$
        (Without mask: $\| C(o_i, v_i) - I_{k,i} \|_1$) [S2].
    *   **View-Dependence Normalization Loss ($L_{vdn}$):** L1 loss between rendered feature $\Psi(o_i, v_i)$ and normalized distillation feature $\bar{\psi}^l(I_k)[p_i]$:
        $$ L_{vdn} = \frac{1}{n} \sum_{i=1}^n \| \Psi(o_i, v_i) - \bar{\psi}^l(I_k)[p_i] \|_1 $$
        [S2].
    *   **Eikonal Regularization ($L_{reg}$):**
        $$ L_{reg} = \frac{1}{mn} \sum_{i,j} (\| \nabla f(p_{i,j}) \| - 1)^2 $$
        [S2].
7.  **Joint Optimization:** Minimize the total loss:
    $$ L = \lambda_{color} L_{color} + \lambda_{vdn} L_{vdn} + \lambda_{reg} L_{reg} $$
    Update $f, c, F$ via gradient descent. Optionally, update $\psi$ if the discrepancy between its prediction and self-supervision is significant; otherwise, freeze $\psi$ to reduce training time [S2].
8.  **Extract Geometry:** Extract the mesh from the zero-level set of the trained SDF $f$ using marching cubes or similar surface extraction techniques [S2].

**Parameters**
*   **MLP Layers:** 4 layers for $c$ and $F$ [S2].
*   **Hidden Dimension:** 256 for $c$ and $F$ [S2].
*   **Distillation Layer Index ($l$):** Set to 1, using features from the first Conv block of the distillation encoder [S2].
*   **Batch Size:** 512 [S2].
*   **Loss Weights:** $\lambda_{color}, \lambda_{vdn}, \lambda_{reg}$ are hyperparameters. Specific values are not provided in the sources [S2].
*   **Training Steps:** 300K steps [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# VDN-NeRF Training Loop
# Inputs: Images I_k, Poses, Masks M_k (optional)
# Networks: f (SDF), c (Radiance), F (Feature), psi (Distillation)

def compute_density(sdf_value, sdf_gradient_along_ray, scaling_factor):
    # rho(t) = max( (s / Phi_s(f(p(t)))) * (-d/dt f(p(t))), 0 )
    # Note: Phi_s is a scaling factor function, s is a constant.
    # The term -d/dt f(p(t)) is the directional derivative of SDF along the ray.
    derivative = dot(sdf_gradient_along_ray, ray_direction)
    density = max((scaling_constant / scaling_factor_function(sdf_value)) * (-derivative), 0)
    return density

def volume_render(points, weights, color_fn, feature_fn):
    # C = sum(w(t) * c(p(t), v))
    # Psi = sum(w(t) * F(p(t), v))
    color = sum(weights * color_fn(points))
    feature = sum(weights * feature_fn(points))
    return color, feature

def normalize_features(distillation_features):
    # Normalize the feature map from the distillation network.
    # Exact normalization formula not specified in sources [S2].
    # Assumed to be a standard normalization (e.g., mean-variance or min-max)
    # applied to dilute view-dependent variation.
    return normalize(distillation_features)

def train_vdn_nerf(images, poses, masks, num_steps=300000):
    # Initialize networks
    f = init_sdf_mlp()
    c = init_radiance_mlp()
    F = init_feature_mlp()
    psi = init_wavelet_monodepth()
    
    # Pretrain psi on in-domain data
    pretrain_distillation_network(psi, in_domain_data)
    
    for step in range(num_steps):
        # Sample rays and points
        rays, points, ray_directions = sample_rays(images, poses)
        
        # Forward pass through SDF
        sdf_values = f(points)
        sdf_gradients = compute_gradients(f, points)
        
        # Compute density
        densities = compute_density(sdf_values, sdf_gradients, ray_directions)
        
        # Compute transmittance and weights
        transmittance = compute_transmittance(densities)
        weights = transmittance * densities
        
        # Forward pass through Radiance and Feature MLPs
        colors = c(points, ray_directions)
        features = F(points, ray_directions)
        
        # Volume Render
        rendered_colors, rendered_features = volume_render(points, weights, c, F)
        
        # Distillation Step
        rendered_images = reconstruct_images(rendered_colors)
        distillation_features = psi(rendered_images) # Get feature map from layer l=1
        normalized_distillation_features = normalize_features(distillation_features)
        
        # Compute Losses
        # L_color: L1 between rendered and ground truth, masked if available
        color_loss = 0
        for i in range(batch_size):
            target = images[i]
            pred = rendered_colors[i]
            mask = masks[i] if masks else 1.0
            color_loss += l1_loss(pred, target) * mask
        color_loss /= batch_size
        
        # L_vdn: L1 between rendered feature and normalized distillation feature
        vdn_loss = 0
        for i in range(batch_size):
            # Match rendered feature to normalized distillation feature at sample points
            # Note: rendered_features is integrated, distillation features are per-pixel/feature-map
            # The source implies matching the integrated feature Psi to the normalized feature
            # projected or sampled at the ray points.
            # Simplified: L1 between rendered feature vector and normalized feature vector
            vdn_loss += l1_loss(rendered_features[i], normalized_distillation_features[i])
        vdn_loss /= batch_size
        
        # L_reg: Eikonal
        eikonal_loss = 0
        for i in range(batch_size):
            for j in range(num_samples):
                grad_norm = norm(compute_gradients(f, points[i][j]))
                eikonal_loss += (grad_norm - 1)**2
        eikonal_loss /= (batch_size * num_samples)
        
        # Total Loss
        total_loss = lambda_color * color_loss + lambda_vdn * vdn_loss + lambda_reg * eikonal_loss
        
        # Backpropagate and update f, c, F
        update_networks(f, c, F, total_loss)
        
        # Optionally update psi if discrepancy is large
        if should_update_distillation_network(psi, rendered_images):
            update_networks(psi, distillation_loss)
            
    return f, c, F, psi
```

**Edge Cases and Pitfalls**
*   **Lighting Complexity:** The method's ability to adapt to intricate lighting scenarios is restricted and depends on the NeRF's learning potential. Significant alterations in lighting or intricate surface characteristics may require additional adjustments [S1].
*   **Distillation Network Update:** If the discrepancy between the distillation network's prediction and self-supervision is small, the distillation network can be frozen to reduce training time [S2].
*   **Shape-Radiance Ambiguity:** While VDN-NeRF minimizes the effect of shape-radiance ambiguity, it does not eliminate it entirely. The normalization aligns the optimal capacity but requires careful tuning of the view-dependent capacity if the scene's view-dependence is extreme [S2].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 300K steps, converging in about 11 hours on a single NVIDIA RTX3090 GPU [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On the BlendedMVS dataset, VDN-NeRF achieves an Intersection-over-Union (IoU) of 0.854, L1 Chamfer Distance of 0.397, L2 Chamfer Distance of 0.827, Normal Consistency of 0.845, and f-score of 0.834 [S2].
*   **Strengths:** Improves geometry without changing the volume rendering pipeline; effective under dynamic lighting and non-Lambertian surfaces; aligns optimal capacity across scenes [S2].
*   **Limitations:** Restricted capability for intricate lighting scenarios; depends on NeRF's learning potential; may require additional adjustments for significant lighting changes [S1].

## Background
VDN-NeRF was proposed by Bingfan Zhu, Yanchao Yang, Xulong Wang, Youyi Zheng, and Leonidas Guibas in 2023 [S2]. It addresses the fundamental challenge of reconstructing geometry and appearance from 2D images, where standard NeRFs suffer from shape-radiance ambiguity, especially under non-Lambertian surfaces and dynamic lighting [S2]. The method builds on the observation that the optimal capacity for the view-dependent color function varies with the level of view-dependence in a scene, leading to suboptimal geometry if a fixed capacity is used [S2]. By introducing view-dependence normalization via self-distillation, VDN-NeRF provides a simple and effective way to improve geometric reconstruction without explicit modeling of physical factors [S2].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] VDN-NeRF: Resolving Shape-Radiance Ambiguity via View-Dependence Normalization, https://doi.org/10.1109/CVPR52729.2023.00012, fetched 2026-10-29
