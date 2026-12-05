# Depth Priors and Initialization
## Overview
Depth Priors and Initialization provides external geometric constraints to stabilize neural radiance field optimization, particularly for under-constrained single-view reconstruction or textureless surfaces [S1, G]. It differs from sibling methods like [Direct Depth Supervision](11396-direct-depth-supervision.md) and [Robust Depth Loss](9368-robust-depth-loss.md) by emphasizing geometry field initialization and canonical coordinate alignment of external depth estimates, rather than applying only pixel-wise depth losses during training [G, 8679-single-view-nerf-training-with-depth-map.md].
## Shared principles
This family builds on the differentiable volume rendering framework [8586-regularization-and-loss-functions.md], where gradients flow from the loss $\mathcal{L}$ back through the rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and depth $\hat{\mathbf{D}}(\mathbf{r})$ to the network parameters $\theta$ (density $\sigma$ and color $\mathbf{c}$) [G].
The rendering process computes expected color and depth along rays $r(t) = o + td$ using sample points $t_i$ with weights $w_i = T(t_i)\rho(t_i)$, where $\rho(t_i) = 1 - \exp(-\sigma(\mathbf{r}(t_i))(t_{i+1} - t_i))$ and $T(t_i) = \prod_{j=1}^{i-1} (1 - \rho(t_j))$ [G]. The rendering weights $w_i$ serve as the probability distribution of absorption along the ray, often denoted as $h(t) = T(t)\sigma(t)$, which is used in distributional geometric losses [G].
The rendered depth is typically the expected distance along the ray:
$$ \hat{D}(\mathbf{r}) = \sum_{i=1}^N w_i t_i $$
where $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$ are the rendering weights, $t_i$ are sample depths, and $T_i$ is the accumulated transmittance [G].
Gradients are backpropagated through the differentiable volume rendering process to update the density and color field parameters [G].
## Subtopics

### [Single-view NeRF Training with Depth Map](8679-single-view-nerf-training-with-depth-map.md)
This method addresses the under-constrained optimization problem of single-view NeRF reconstruction by initializing the geometry of visible regions using a 360-degree depth estimation [8679-single-view-nerf-training-with-depth-map.md]. It builds on [Depth Priors and Initialization](15188-depth-priors-and-initialization.md) and sets itself apart from sibling methods like [Depth Supervision](14220-depth-supervision.md) by explicitly constructing a canonical panorama depth map from multiple perspective projections via deformable alignment before integrating it into the NeRF training loop, rather than applying depth loss directly to raw perspective estimates or using multi-view consistency [8679-single-view-nerf-training-with-depth-map.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_l1_loss(a, b):
    diff = a - b
    return torch.sum(torch.where(torch.abs(diff) < 1, 0.5 * diff**2, torch.abs(diff) - 0.5))

def single_view_nerf_with_depth(panorama_rgb, depth_estimator, k=20):
    # Step 1: Project panorama to K perspective views
    perspective_images = []
    for view_idx in range(k):
        # Projective transformation from equirectangular to perspective (not specified in sources)
        img = project_panorama_to_perspective(panorama_rgb, view_idx)
        perspective_images.append(img)

    # Step 2: Estimate depth for each perspective view
    perspective_depth_maps = []
    for img in perspective_images:
        # Estimate depth using monocular model
        depth_map = depth_estimator.predict(img)
        perspective_depth_maps.append(depth_map)

    # Step 3: Deformable Alignment to canonical panorama depth map
    canonical_depth_map = initialize_canonical_depth(k, panorama_rgb.shape)
    scales = torch.ones(k)
    biases = torch.zeros(k, *panorama_rgb.shape)

    optimizer_align = torch.optim.Adam([canonical_depth_map, scales, biases], lr=1e-3)
    for align_step in range(num_align_steps):
        optimizer_align.zero_grad()
        loss_align = 0
        for view_idx in range(k):
            v_bar = perspective_depth_maps[view_idx]
            v_aligned = v_bar * scales[view_idx] + biases[view_idx]
            # Map to panorama coordinates (not specified in sources)
            v_pano_coords = map_perspective_to_pano_coords(view_idx)
            v_pano = canonical_depth_map[v_pano_coords]

            data_loss = smooth_l1_loss(v_aligned, v_pano)
            loss_align += data_loss

            tv_loss = smooth_l1_loss(biases[view_idx][:, 1:], biases[view_idx][:, :-1])
            tv_loss += smooth_l1_loss(biases[view_idx][1:, :], biases[view_idx][:-1, :])
            loss_align += tv_loss

        loss_align.backward()
        optimizer_align.step()

    # Step 4: Train NeRF with RGB and Aligned Depth
    nerf = initialize_nerf()
    optimizer_nerf = torch.optim.Adam(nerf.parameters(), lr=1e-4)

    for train_step in range(num_train_steps):
        optimizer_nerf.zero_grad()
        loss_nerf = 0
        rays = sample_rays_from_panorama(panorama_rgb)

        for ray in rays:
            c_hat, d_hat = render_nerf(nerf, ray)
            c_gt = get_color_from_panorama(panorama_rgb, ray)
            pano_coords = ray_to_pano_coords(ray)
            d_bar = get_depth_from_canonical_map(canonical_depth_map, pano_coords)

            color_loss = smooth_l1_loss(c_hat, c_gt)
            depth_loss = smooth_l1_loss(d_hat, d_bar)
            loss_nerf += color_loss + depth_loss

        loss_nerf.backward()
        optimizer_nerf.step()

    return nerf
```

### [Depth Supervision](14220-depth-supervision.md)
Depth Supervision is a training technique that improves reconstructed geometry by providing depth priors using off-the-shelf depth estimation models, resulting in better geometry and reduced number of floaters [14220-depth-supervision.md]. It differs from [Single-view NeRF Training with Depth Map](8679-single-view-nerf-training-with-depth-map.md) by explicitly integrating external monocular depth priors rather than relying solely on photometric consistency, and builds on [Depth Priors and Initialization](15188-depth-priors-and-initialization.md) shared principles [14220-depth-supervision.md].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_depth_loss(rendered_depth, target_depth, valid_mask):
    valid_r = [rendered_depth[i] for i in range(len(rendered_depth)) if valid_mask[i]]
    valid_t = [target_depth[i] for i in range(len(target_depth)) if valid_mask[i]]
    return sum((r - t) ** 2 for r, t in zip(valid_r, valid_t)) / len(valid_r)

def refit_depth_to_prior(depth_map, prior_cloud):
    # Sources do not specify the exact refitting algorithm; standard least-squares scale alignment is used.
    valid_d = [d for d in depth_map if d > 0]
    if not valid_d:
        return depth_map, False
    scale = sum(prior_cloud) / len(prior_cloud) / (sum(valid_d) / len(valid_d))
    return [d * scale for d in depth_map], True

def train_step(scene_params, images, depths, prior_cloud, use_depth_loss):
    rendered_depth = render_expected_depth(scene_params, camera_poses)
    total_loss = sum((c - i) ** 2 for c, i in zip(rendered_depth, images)) / len(images)
    if use_depth_loss:
        refitted_depths = []
        valid_masks = []
        for d in depths:
            refitted, success = refit_depth_to_prior(d, prior_cloud)
            refitted_depths.append(refitted)
            valid_masks.append(success)
        valid_mask = all(valid_masks)
        depth_loss = compute_depth_loss(rendered_depth, refitted_depths, valid_mask)
        total_loss = total_loss + depth_loss
    return total_loss
```

### Depth Supervision with Planar Architectural Depth Priors
This variant incorporates precomputed depth estimates for floor, ceiling, and walls into NeRF training to enforce geometric constraints on textureless planar surfaces [S1]. The process involves computing depth estimates for these architectural elements using semantic segmentation, then incorporating these priors into training with MSE and BoundL losses alongside photometric loss [S1]. The BoundL tolerance $\delta$ is set to 1 mm [S1]. For the bedroom scene, loss weights are $\lambda_{color} = 10$ and $\lambda_{depth} = 10$; for the living room scene, $\lambda_{color} = 1$ and $\lambda_{depth} = 1$ [S1]. The RMSE of these priors against ground truth is 2.786 mm (bedroom) and 3.201 mm (living room) [S1]. This approach converges in 120,000 iterations, which is faster than photometric-only (200,000 iterations) and patch-regularization (280,000 iterations) methods, as depth supervision enables quick identification of empty spaces and concentrates sampling on occupied regions [S1].

## Background
The use of depth priors in NeRF optimization emerged to address the "floaters" artifacts common in textureless regions and the ambiguity inherent in single-view reconstruction [S1, G]. Early applications utilized off-the-shelf monocular depth estimators to provide scale and geometric constraints [14220-depth-supervision.md]. Subsequent work focused on aligning these estimates to canonical coordinate systems for 360-degree panoramas [8679-single-view-nerf-training-with-depth-map.md] and leveraging semantic segmentation for architectural priors [S1].
## Sources
[S1] Improving Geometric Consistency for 360-Degree Neural Radiance Fields in Indoor Scenarios, https://arxiv.org/abs/2503.13710v1, fetched 2026-10-27
