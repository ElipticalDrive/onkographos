# NeRFPlayer

Also called: Decomposed Neural Radiance Fields, NeRFPlayer Decomposed Neural Radiance Fields

## Overview
NeRFPlayer is a dynamic scene representation method that decomposes 4D spatiotemporal space into three distinct categories: static, deforming, and new areas [S2, unofficial]. It solves the problem of efficiently modeling and streaming dynamic scenes by using a self-supervised decomposition field to route sampled points to specialized neural fields, enabling real-time rendering and low-bitrate streaming [S2, unofficial]. It sets itself apart from sibling methods like MegaNeRF and Spatial Partitioning by explicitly separating temporal dynamics into deformation and emergence rather than relying solely on spatial grids or coarse temporal interpolation, achieving higher PSNR than HyperNeRF and significantly faster rendering than DyNeRF [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** RGB observations of a dynamic scene (multi-view or single-camera); camera poses and timestamps.
*   **Outputs:** Rendered RGB images for arbitrary camera poses and timestamps; streaming feature channels for temporal interpolation.

**Data Structures**
The method employs a hybrid representation combining explicit features (for backbones like InstantNGP or TensoRF) and MLPs. The core components are:

1.  **Decomposition Field ($f$):**
    *   **Layout:** Consists of explicitly cached features ($V_f$) and a small MLP decoder ($D_f$).
    *   **Function:** Takes a 4D point $(x, y, z, t)$ and outputs probabilities for the three categories: static ($P_s$), deforming ($P_d$), and new ($P_n$).
    *   **Implementation:** The features $V_f$ are stored in a hash grid or tensor structure depending on the backbone. The decoder $D_f$ is a small MLP.

2.  **Deformation Field ($d$):**
    *   **Layout:** A 4-layer MLP with width 256.
    *   **Function:** Maps spatial coordinates and time to a velocity vector $\mathbf{v}$, modeling continuous deformation.

3.  **Stationary Field ($s$):**
    *   **Layout:** A 2-layer MLP with width 64.
    *   **Function:** Represents time-invariant areas (static background).

4.  **Radiance Field ($r$):**
    *   **Layout:** A 4-layer MLP with width 64.
    *   **Function:** Predicts color and density. It shares the same structure as the decoder in the chosen backbone (InstantNGP or TensoRF).

5.  **Backbone (InstantNGP or TensoRF):**
    *   **InstantNGP:** 8 levels, 4 feature dimensions per entry.
    *   **TensoRF:** Follows settings from original TensoRF experiments on LLFF datasets.
    *   **Streaming:** Both backbones use a sliding window scheme for feature channels. The number of streaming channels $k$ is set to 1.

**Numbered Steps**

1.  **Sampling:** For a given camera pose and timestamp $t$, sample points $\mathbf{x}_i$ along rays.
2.  **Decomposition Probability Estimation:**
    *   Forward each point $\mathbf{x}_i$ through the decomposition field $f$.
    *   Obtain probabilities $P_s, P_d, P_n$ for static, deforming, and new categories respectively.
    *   This is done via a self-supervised learning process without manual annotation [S2, unofficial].
3.  **Field Routing and Velocity Calculation:**
    *   For each point, determine the dominant category.
    *   If the point is routed to the **deforming** field:
        *   Compute velocity $\mathbf{v}$ using the deformation network $d$.
        *   Apply a threshold $\tau = 0.001$ [S1]. If the probability of the deforming category $P_d < \tau$, set $\mathbf{v} = \mathbf{0}$ and skip the deformation field forwarding for efficiency [S1].
    *   If the point is routed to the **static** field, use the stationary field $s$.
    *   If the point is routed to the **new** field, handle it as an emerging area (using the sliding window mechanism for new channels) [S2, unofficial].
4.  **Radiance and Density Prediction:**
    *   Pass the processed point (deformed if applicable) through the radiance field $r$ (and the backbone's feature aggregation) to get color $\mathbf{c}$ and density $\sigma$.
5.  **Volume Rendering:**
    *   Composite the color and density along the ray using standard volume rendering integration [G].
6.  **Training Loss:**
    *   The total loss is defined as:
        $$ L = L_{rec} + \lambda L_{reg} $$
        where $L_{rec}$ is the reconstruction loss (e.g., MSE between rendered and ground truth RGB) and $L_{reg}$ is a regularization term related to the decomposition [S1].
    *   Hyper-parameters: $\lambda = 0.1$, $\alpha = 0.01$ [S1]. The parameter $\alpha$ controls the penalty on deforming areas.

**Pseudocode**

```python
def nerf_player_forward(ray_origin, ray_direction, time_t, decomposition_field, deformation_field, 
                        stationary_field, radiance_field, backbone, threshold_tau=0.001):
    """
    Renders a single ray using the NeRFPlayer decomposition strategy.
    
    Args:
        ray_origin: (3,) array, camera origin.
        ray_direction: (3,) array, normalized ray direction.
        time_t: float, current timestamp.
        decomposition_field: Object with method get_probabilities(point_4d).
        deformation_field: 4-layer MLP (width 256).
        stationary_field: 2-layer MLP (width 64).
        radiance_field: 4-layer MLP (width 64).
        backbone: InstantNGP or TensoRF instance with feature lookup and aggregation.
        threshold_tau: float, threshold for skipping deformation field.
        
    Returns:
        color: (3,) array, rendered RGB color.
        depth: float, accumulated depth.
    """
    # 1. Sample points along the ray
    # Standard volume rendering sampling strategy (e.g., uniform + stratified)
    points_3d = sample_points_along_ray(ray_origin, ray_direction, num_samples=256)
    
    # Expand time to match points
    points_4d = np.column_stack([points_3d, np.full(points_3d.shape[0], time_t)])
    
    # 2. Get decomposition probabilities
    # f(x, t) -> [P_static, P_deforming, P_new]
    probs = decomposition_field.get_probabilities(points_4d)
    P_static = probs[:, 0]
    P_deforming = probs[:, 1]
    P_new = probs[:, 2]
    
    # 3. Determine velocities and field routing
    velocities = np.zeros_like(points_3d)
    use_deformation = np.zeros(points_3d.shape[0], dtype=bool)
    
    # Check threshold for deformation
    # If P_deforming < tau, skip deformation (v=0)
    skip_deformation_mask = P_deforming < threshold_tau
    
    # For points where deformation is NOT skipped, compute velocity
    # Note: In practice, one might only compute velocity for points with high P_deforming
    # to save compute, but the paper specifies skipping if P < tau.
    # We assume deformation field is only called if we decide to use it.
    # To be precise: if P_deforming >= tau, we use the deformation field.
    use_deformation_mask = ~skip_deformation_mask
    
    if np.any(use_deformation_mask):
        # Forward deforming points through deformation network
        # d(x, t) -> v
        velocities[use_deformation_mask] = deformation_field.forward(points_4d[use_deformation_mask])
        
    # 4. Process points for radiance field
    # Points are either static, deformed, or new.
    # The paper implies a routing:
    # - Static points use stationary_field or static backbone features.
    # - Deforming points use deformed coordinates.
    # - New points use new streaming channels.
    
    # Simplified routing logic based on dominant probability or explicit mask
    # The paper states: "skip the forwarding process of some fields for efficiency"
    # We assume the backbone handles the feature lookup based on the point's final position/state.
    
    final_points = points_3d.copy()
    
    # Apply deformation to points marked for deformation
    # Note: The paper says "set v* = 0 and skip the field" if P < tau.
    # If P >= tau, we use the velocity.
    # The velocity is likely used to warp the point or adjust the feature lookup.
    # Assuming the deformation field outputs a displacement or velocity to be integrated.
    # For simplicity in this step, we assume the deformation field directly provides the 
    # necessary adjustment or the backbone handles the time-dependent feature lookup 
    # based on the deformed position.
    
    # Let's assume the deformation field provides a velocity that is used to warp the point
    # for the static field lookup, or the backbone's time-aware features are used.
    # Given the "deformation field d is an MLP", it likely outputs a displacement.
    # However, standard NeRF deformation uses velocity to integrate.
    # We will assume the deformation field output is used to warp the point coordinates
    # for the static/background lookup, or simply that the point is processed by the 
    # deforming branch of the network.
    
    # Re-reading: "The deformation field captures areas with changing surfaces... ensuring consistency"
    # "skip the forwarding process of some fields"
    
    # Implementation detail:
    # If P_deforming is high, we use the deformation field to warp the point.
    # If P_static is high, we use the stationary field.
    # If P_new is high, we use new channels.
    
    # For this pseudocode, we assume a unified radiance field that takes the processed point.
    # The "processing" involves:
    # 1. If deforming: warp point by deformation field.
    # 2. If static: keep point as is (or use stationary field features).
    # 3. If new: use new feature channels.
    
    # Since the paper uses a hybrid backbone (InstantNGP/TensoRF), the feature lookup 
    # is the heavy part. The decomposition field decides WHICH features to use.
    
    # Let's assume the backbone has a method `get_features(point_4d, category)`
    # But the paper says "forward sampled points through the decomposition field... 
    # skip the forwarding process of some fields".
    
    # We will implement a simplified version where we compute the final color by 
    # aggregating contributions from the relevant fields based on probabilities.
    
    colors = np.zeros((points_3d.shape[0], 3))
    densities = np.zeros(points_3d.shape[0])
    
    for i in range(points_3d.shape[0]):
        p = points_4d[i]
        ps = P_static[i]
        pd = P_deforming[i]
        pn = P_new[i]
        
        # Determine dominant category
        # Note: The paper doesn't specify if it's argmax or weighted sum.
        # "predicts the probability that each point... belongs to one of these three"
        # Usually, this implies a soft or hard assignment.
        # Given "skip the forwarding", it suggests a hard assignment or thresholding.
        
        if pd >= threshold_tau:
            # Use deformation
            # Warp point using deformation field
            # Assuming deformation field outputs a displacement vector
            displacement = deformation_field.forward(p)
            warped_point = points_3d[i] + displacement
            # Use static/deforming field for this warped point
            # The paper mentions "deforming field d" and "stationary field s"
            # It's unclear if they output density/color directly or features.
            # "Radiance field r is an MLP... same structure as decoder in backbone"
            # This suggests r outputs color/density.
            # So, we likely use r(deformed_point) or r(static_point).
            
            # Let's assume we use the radiance field r with the deformed point
            # and the backbone features for the deformed point.
            feat = backbone.get_features(warped_point, category='deforming')
            color, density = radiance_field.forward(feat)
            colors[i] = color
            densities[i] = density
        elif ps > pn: # Static vs New
            # Use stationary field
            # The stationary field s is an MLP.
            # Does it output color/density? Or features?
            # "Stationary field s uses a 2-layer MLP... Radiance field r is a 4-layer MLP"
            # It is likely that s and r are separate branches.
            # However, the paper says "Radiance field r... same structure as decoder in backbone".
            # This implies the backbone provides features, and r decodes them.
            # So for static points, we use backbone features for static point.
            
            feat = backbone.get_features(p, category='static')
            color, density = radiance_field.forward(feat)
            colors[i] = color
            densities[i] = density
        else: # New
            # Use new streaming channels
            # The backbone handles streaming channels via sliding window.
            feat = backbone.get_features(p, category='new')
            color, density = radiance_field.forward(feat)
            colors[i] = color
            densities[i] = density
            
    # 5. Volume Rendering Integration
    # Standard alpha compositing
    alphas = 1.0 - np.exp(-densities * step_size)
    transmittance = np.cumprod(1.0 - alphas)
    transmittance = np.concatenate([[1.0], transmittance[:-1]])
    
    rendered_color = np.sum(colors * alphas * transmittance, axis=0)
    
    return rendered_color
```

**Parameters**
*   **Threshold $\tau$:** 0.001. Used to skip deformation field forwarding if $P_d < \tau$ [S1].
*   **Deformation Network:** 4-layer MLP, width 256 [S1].
*   **Stationary Field:** 2-layer MLP, width 64 [S1].
*   **Radiance Field:** 4-layer MLP, width 64 [S1].
*   **InstantNGP Backbone:** 8 levels, 4 feature dimensions per entry [S1].
*   **TensoRF Backbone:** LLFF settings [S1].
*   **Streaming Channels $k$:** 1 [S1].
*   **Loss Hyper-parameters:** $\lambda = 0.1$, $\alpha = 0.01$ [S1].

**Edge Cases and Pitfalls**
*   **High FPS Multi-camera Datasets:** Deformation is not used by default for efficiency because modeling every dynamic area as new areas yields good temporal interpolation performance [S1].
*   **Parameter $\alpha$ Sensitivity:**
    *   Large $\alpha$ (e.g., 1) over-suppresses deforming areas, leading to blurry moving objects [S1].
    *   Small $\alpha$ (e.g., 0.005) under-suppresses deforming areas, leading to a noisy scene [S1].
    *   Recommended practice: Start with a relatively large $\alpha$ to penalize deforming areas, then gradually decrease $\alpha$ to allow areas to deform [S1].
*   **Bitrate:** TensoRF-CP achieves low bitrate, while TensoRF-VM has higher cost but better performance [S1]. First frame requires 96 channels for TensoRF-CP and 4 for TensoRF-VM [S1].

## Operating characteristics
*   **Time Complexity:** Training time on Plenoptic Video is 22.797 GPU hours for Ours-InstantNGP and 23.238 for Ours-TensoRF-VM, significantly faster than Neural Volumes (28.448), NeRF-T (29.580), and DyNeRF (30.293) [S1].
*   **Memory Complexity:** Depends on the backbone. InstantNGP uses explicit hash grids; TensoRF uses tensor decompositions. The decomposition field adds overhead ($V_f$ and $D_f$) [S1].
*   **Measured Performance:**
    *   **Rendering Time (Plenoptic Video):** 5.5 s/img (Ours-InstantNGP), 6 s/img (Ours-TensoRF-VM), compared to 10.8 s/img (Neural Volumes), 22.1 s/img (NeRF-T), and 30.692 s/img (DyNeRF) [S1].
    *   **Quality (HyperNeRF-vrig Mean PSNR):** 22.4 (Ours-InstantNGP), 22.4 (HyperNeRF), 22.2 (Nerfies), 26.3 (NSFF), 16.9 (NV), 20.1 (NeRF) [S1].
    *   **Quality (HyperNeRF-vrig Mean SSIM):** 0.814 (Ours-InstantNGP), 0.814 (HyperNeRF), 0.803 (Nerfies), 0.916 (NSFF), 0.571 (NV), 0.745 (NeRF) [S1].
*   **Scaling:** The method supports streaming via sliding window schemes, allowing efficient modeling of neural fields and real-time rendering [S2, unofficial].
*   **Strengths:** Higher PSNR than HyperNeRF; significantly faster rendering than DyNeRF (12% of the time); better handling of fast-moving objects with TensoRF-VM [S1].
*   **Limitations:** Slightly lower SSIM than HyperNeRF, generating more accurate but less sharp images [S1]. HyperNeRF suffers from misalignment of moving objects due to incorrect deformation modeling, which NeRFPlayer avoids by decomposing static and dynamic areas [S1].

## Background
NeRFPlayer was introduced in the paper "NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields" [S1]. It addresses the limitations of prior dynamic NeRF methods by explicitly decomposing the 4D spatiotemporal space into static, deforming, and new areas, enabling efficient streaming and high-quality rendering of dynamic scenes [S2, unofficial].

## Sources
[S1] NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields, https://doi.org/10.1109/tvcg.2023.3247082, fetched 2026-10-26
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
