# Single-view NeRF Training with Depth Map

Also called: Depth-guided Single-view NeRF, Single-view NeRF with Depth Initialization

## Overview
This method addresses the under-constrained optimization problem of single-view NeRF reconstruction by initializing the geometry of visible regions using a 360-degree depth estimation [S1]. It sets itself apart from sibling methods like [Depth Supervision](14220-depth-supervision.md) by using depth maps not merely as a regularization term during training, but as a foundational initialization step for the scene geometry via deformable alignment of perspective projections [S1].

## How it works
**Inputs:** A single input panorama $I_{\text{rgb}}$ [S1].
**Outputs:** A trained NeRF model $f_{\text{nerf}}$ parameterized by density $\sigma$ and color $\mathbf{c}$, optimized for visible regions [S1].

**Data Structures:**
1. **Perspective Projections:** A set of $K$ perspective images $\{\bar{I}_{\text{rgb}}^k\}_{k=1}^K$ and their corresponding estimated depth maps $\{\bar{I}_d^k\}_{k=1}^K$ [S1].
2. **Canonical Panorama Depth Map:** A learnable depth map $I_d$ of the same resolution as $I_{\text{rgb}}$ [S1].
3. **Alignment Parameters:** For each perspective view $k$, a global scale factor $w_k$ and a local bias field $\{b_{k,i,j}\}$ corresponding to pixel coordinates $(i,j)$ [S1].

**Numbered Steps:**

1. **Perspective Projection:** Project the single input panorama $I_{\text{rgb}}$ into $K$ perspective images $\{\bar{I}_{\text{rgb}}^k\}$ using different viewing directions. The standard value for $K$ is 20 [S1]. This is necessary because monocular depth estimators are typically trained on limited field-of-view images and fail on 360-degree panoramas warped into rectangular matrices [S1].
2. **Monocular Depth Estimation:** Apply a pre-trained depth estimation model to each perspective image $\bar{I}_{\text{rgb}}^k$ to obtain depth maps $\{\bar{I}_d^k\}$ [S1]. Note that due to scale ambiguity in single-view depth estimation, depth values in overlapping regions across different views may differ significantly [S1].
3. **Deformable Alignment:** Align the perspective depth maps $\{\bar{I}_d^k\}$ to a canonical learnable panorama depth map $I_d$ by optimizing the following objective:
   $$ \sum_{k,i,j} \left\| \bar{v}_{i,j}^k w_k + b_{k,i,j} - v_{M(i,j)} \right\| + L_s(b_{i,j+1}, b_{i,j}) + L_s(b_{i+1,j}, b_{i,j}) $$
   Where:
   * $\bar{v}_{i,j}^k$ is the pixel value of depth map $\bar{I}_d^k$ at coordinates $(i,j)$ [S1].
   * $v_{M(i,j)}$ is the pixel value of the canonical panorama depth map $I_d$ at the coordinate mapped from $(i,j)$ via projective operation $M$ [S1].
   * $w_k$ is the scale factor for view $k$ [S1].
   * $b_{k,i,j}$ is the local bias for pixel $(i,j)$ in view $k$ [S1].
   * $L_s$ is the smooth L1 loss [S1].
   * The second term is a total variation term applied to the local bias values $\{b_{k,i,j}\}$ to ensure spatial smoothness [S1].
4. **NeRF Training:** Train the single-view NeRF using the RGB panorama $I_{\text{rgb}}$ and the aligned depth map $I_d$ [S1]. The optimization minimizes the combined color and depth reconstruction loss $\mathcal{L}_{\text{nerf}}'$:
   $$ \mathcal{L}_{\text{nerf}}' = \sum_{\mathbf{r} \in \mathcal{R}} \left( \|\hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|^2 + \|\hat{D}(\mathbf{r}) - \bar{D}(\mathbf{r})\|^2 \right) $$
   Where:
   * $\mathbf{r}$ represents rays sampled from the panorama [S1].
   * $\hat{\mathbf{C}}(\mathbf{r})$ is the expected pixel color rendered by the NeRF [S1].
   * $\mathbf{C}(\mathbf{r})$ is the ground-truth pixel color from $I_{\text{rgb}}$ [S1].
   * $\hat{D}(\mathbf{r})$ is the expected depth value rendered by the NeRF (computed as $\sum w_i t_i$ as per standard volume rendering [G]).
   * $\bar{D}(\mathbf{r})$ is the corresponding depth pixel value from the aligned depth map $I_d$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_view_nerf_with_depth(panorama_rgb, depth_estimator, num_views=20):
    # Step 1: Project panorama to K perspective views
    perspective_images = []
    for k in range(num_views):
        perspective_images.append(project_panorama_to_perspective(panorama_rgb, direction=k))
        
    # Step 2: Estimate depth for each perspective view
    perspective_depth_maps = []
    for img_k in perspective_images:
        perspective_depth_maps.append(depth_estimator(img_k))
        
    # Step 3: Deformable Alignment to canonical panorama depth map
    canonical_depth_map = initialize_depth_map(panorama_rgb.shape)
    scales = [1.0 for _ in range(num_views)]
    biases = [zeros_like(perspective_depth_maps[k]) for k in range(num_views)]
    
    # Optimize alignment parameters to align perspective depths to canonical map
    # Loss: Data term + Total Variation on biases
    # Note: Standard optimization loop (e.g., Adam) is assumed [G]
    for iteration in range(num_alignment_iterations):
        loss = 0
        for k in range(num_views):
            depth_k = perspective_depth_maps[k]
            # Map coordinates from perspective view k to panorama coordinates
            mapped_coords = map_perspective_to_panorama(k)
            
            # Get canonical depth at mapped coordinates
            canonical_vals = sample_depth_at_coords(canonical_depth_map, mapped_coords)
            
            # Data alignment term: || v_bar * w + b - v_M ||
            aligned_depth = depth_k * scales[k] + biases[k]
            data_loss = smooth_l1_loss(aligned_depth, canonical_vals)
            loss += data_loss
            
            # Total variation regularization on biases
            tv_loss = smooth_l1_loss(biases[k][:, 1:], biases[k][:, :-1]) + \
                      smooth_l1_loss(biases[k][1:, :], biases[k][:-1, :])
            loss += tv_loss
            
        # Standard gradient descent update [G]
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
    # Step 4: Train NeRF with RGB and Aligned Depth
    nerf_model = initialize_nerf()
    optimizer_nerf = Adam(nerf_model.parameters(), lr=learning_rate)
    
    for iteration in range(num_nerf_iterations):
        # Sample rays from panorama
        rays = sample_rays_from_panorama(panorama_rgb)
        
        # Render color and depth from NeRF
        rendered_color, rendered_depth = render_nerf(nerf_model, rays)
        
        # Get ground truth color and depth
        gt_color = get_color_from_rays(panorama_rgb, rays)
        gt_depth = get_depth_from_rays(canonical_depth_map, rays)
        
        # Compute loss
        color_loss = mse_loss(rendered_color, gt_color)
        depth_loss = mse_loss(rendered_depth, gt_depth)
        loss = color_loss + depth_loss
        
        loss.backward()
        optimizer_nerf.step()
        optimizer_nerf.zero_grad()
        
    return nerf_model
```

**Edge Cases and Pitfalls:**
* **Scale Ambiguity:** Monocular depth estimation suffers from scale ambiguity. The deformable alignment step explicitly handles this by learning scale factors $w_k$ and biases $b_{k,i,j}$ [S1].
* **Invisible Regions:** The trained NeRF $f_{\text{nerf}}$ only works for visible regions of the single panorama. Invisible regions require additional completion methods, such as collaborative RGBD inpainting [S1].
* **Projection Mismatch:** The projective operation $M$ must accurately map perspective coordinates to panorama coordinates to ensure correct alignment [S1].

## Operating characteristics
* **Time Complexity:** The method requires an initial alignment phase involving optimization over $K$ views and a subsequent NeRF training phase. The alignment step adds overhead proportional to $K$ and the number of alignment iterations [S1].
* **Memory Complexity:** Requires storing $K$ perspective depth maps and the canonical depth map. The NeRF model memory is standard for the chosen resolution and network size [S1].
* **Strengths:** Provides accurate geometry initialization for visible regions, addressing the under-constrained nature of single-view reconstruction [S1].
* **Limitations:** Only reconstructs visible regions; invisible regions are not handled by this specific method [S1]. Relies on the quality of the monocular depth estimator [S1].

## Background
This method was introduced in the paper "PERF: Panoramic Neural Radiance Field From a Single Panorama" [S1]. It addresses the limitation of previous single-view NeRF methods that did not fully address geometry consistency, such as SPInNeRF which inpaints depth maps but lacks geometry consistency mechanisms [S1]. The approach builds on 360MonoDepth [51] for depth estimation and integrates it into the NeRF training loop [S1].

## Sources
[S1] PERF: Panoramic Neural Radiance Field From a Single Panorama, https://doi.org/10.1109/tpami.2024.3387307, fetched 2026-10-26
