# Cross-view Self-enhancement

Also called: CSE

## Overview
Cross-view Self-enhancement (CSE) is a regularization strategy for semantic NeRFs that replaces view-inconsistent 2D CLIP supervision with 3D-consistent pseudo-labels generated from the model itself [S1]. It addresses the ambiguity caused by 2D vision-language models failing to maintain consistent object identities across diverse perspectives [S1]. Unlike standard training that relies solely on initial 2D maps, CSE iteratively refines these maps and synthesizes novel views to enforce multi-view consistency [S1].

## How it works
CSE operates by generating pseudo relevancy maps that serve as cleaner supervision signals than raw CLIP outputs [S1]. It consists of two components: Iterative Pseudo Map Update and Novel Pseudo Map Synthesis [S1].

### Inputs and Outputs
Inputs include the trained semantic NeRF model $\Gamma_\theta$, the set of $N$ training view images $I = \{I_i \in \mathbb{R}^{H \times W \times 3} \mid i \in \{1, \dots, N\}\}$, and the number of novel viewpoints $N^+$ [S1]. Outputs are the refined pseudo relevancy maps for training views $\bar{S}_i$, the novel pseudo relevancy maps $S^+_i$, and the combined loss $L_{CSE}$ [S1].

### Data Structures
A relevancy map is a 2D tensor of shape $H \times W \times C$, where $C$ is the number of semantic classes, and each pixel contains logits or probabilities indicating class presence [G]. A ray set is a collection of rays sampled from the pseudo maps, where rays for training views are sampled from $\bar{S}_i$ and rays for novel views are sampled from $S^+_i$ [S1].

### Steps
1. Initial Training: Train the semantic field for a few iterations using standard 2D CLIP supervision to obtain a preliminary model [S1].
2. Render Initial Predictions: For each training view pose, render the semantic relevancy map $\hat{S}_i$ using the current semantic field $\Gamma_\theta$ [S1].
3. Refine with RSR: Apply the Regularized Semantic Rendering (RSR) strategy to $\hat{S}_i$ to generate refined pseudo relevancy maps $\bar{S}_i$, which ensures fine edges and integral objects [S1]. The update process is defined as $\bar{S}_i = \Phi(\hat{S}_i)$, where $\Phi$ represents the RSR regularization process [S1].
4. Synthesize Novel Views: Generate $N^+$ novel viewpoints, render the semantic field at these poses to get $\hat{S}^+_i$, and apply RSR to produce novel pseudo relevancy maps $S^+_i$ [S1].
5. Compute Losses: Calculate the Pseudo Map Update Loss $L_{PMU} = \sum_r L_{ce}(\hat{S}(r), \bar{S}(r))$ by minimizing the cross-entropy between the rendered prediction $\hat{S}(r)$ and the updated pseudo map $\bar{S}(r)$ for all rays $r$ sampled from the training view pseudo maps [S1]. Calculate the Pseudo Map Synthesis Loss $L_{PMS} = \sum_{r^+} L_{ce}(\hat{S}^+(r^+), S^+(r^+))$ by supervising the novel rendered relevancy maps $\hat{S}^+(r^+)$ using the novel pseudo maps $S^+(r^+)$ in a per-ray manner, where $r^+$ indicates rays sampled from the novel pseudo maps [S1].
6. Combine and Optimize: Calculate the total CSE loss $L_{CSE} = L_{PMU} + L_{PMS}$ and use it to update the semantic field parameters alongside other losses [S1].
7. Iterate: Update the pseudo maps at a regular interval $N$ as training progresses, allowing the supervision signal to improve with the model [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cross_view_self_enhancement(model, training_poses, num_novel_views=60, update_interval=100, max_iterations=1000):
    """
    Implements the Cross-view Self-enhancement (CSE) strategy.
    """
    l_pmu = 0.0
    l_pms = 0.0
    
    for iteration in range(max_iterations):
        # 1. Render initial predictions for training views
        train_maps_hat = []
        for pose in training_poses:
            train_maps_hat.append(render_semantic_map(model, pose))
            
        # 2. Refine with RSR
        train_maps_bar = [apply_rsr(m_hat) for m_hat in train_maps_hat]
        
        # 3. Sample rays and compute L_PMU
        rays_train = sample_rays_from_maps(train_maps_bar, training_poses)
        preds_train = [render_semantic_ray(model, ray) for ray in rays_train]
        targets_train = [interpolate_map_at_ray(ray, m_bar) for ray, m_bar in zip(rays_train, train_maps_bar)]
        l_pmu = sum(cross_entropy_loss(preds_train, targets_train))
        
        # 4. Synthesize novel views
        # Not given in the sources. Generate random camera poses around the scene center [G].
        novel_poses = generate_novel_viewpoints(training_poses, num_novel_views)
        novel_maps_hat = [render_semantic_map(model, pose) for pose in novel_poses]
        novel_maps_plus = [apply_rsr(m_hat) for m_hat in novel_maps_hat]
        
        # 5. Sample rays and compute L_PMS
        rays_novel = sample_rays_from_maps(novel_maps_plus, novel_poses)
        preds_novel = [render_semantic_ray(model, ray) for ray in rays_novel]
        targets_novel = [interpolate_map_at_ray(ray, m_plus) for ray, m_plus in zip(rays_novel, novel_maps_plus)]
        l_pms = sum(cross_entropy_loss(preds_novel, targets_novel))
        
        # 6. Combine and optimize
        l_cse = l_pmu + l_pms
        optimize_model(model, l_cse)
        
        # 7. Iterate
        if iteration % update_interval == 0:
            pass # Maps are regenerated in the next iteration loop
            
    return l_cse

def render_semantic_map(model, pose):
    """Renders the 2D semantic relevancy map for a given camera pose [G]."""
    return model.forward_semantic(pose)

def apply_rsr(map_input):
    """Applies the Regularized Semantic Rendering (RSR) strategy to refine edges and objects [G]."""
    # RSR details are defined in the parent article [G]
    return map_input

def sample_rays_from_maps(maps, poses):
    """Back-projects 2D pixel coordinates to 3D rays using camera intrinsics and poses [G]."""
    rays = []
    for m, p in zip(maps, poses):
        H, W, _ = m.shape
        for y in range(H):
            for x in range(W):
                rays.append(back_project_pixel(x, y, p))
    return rays

def back_project_pixel(u, v, pose):
    """Converts 2D pixel coordinates to a 3D ray given camera pose [G]."""
    fx, fy, cx, cy = pose.intrinsics
    z = 1.0
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    direction = pose.rotation @ np.array([x, y, z])
    return {'origin': pose.position, 'direction': direction / np.linalg.norm(direction), 'intrinsics': (fx, fy, cx, cy)}

def render_semantic_ray(model, ray):
    """Volume-renders the semantic feature along a single ray [G]."""
    return model.forward_semantic_ray(ray)

def interpolate_map_at_ray(ray, pseudo_map):
    """Retrieves the target semantic value by bilinear interpolation at the ray's 2D projection [G]."""
    fx, fy, cx, cy = ray['intrinsics']
    x, y, z = ray['direction']
    u = x * fx / z + cx
    v = y * fy / z + cy
    return bilinear_interpolate(pseudo_map, (u, v))

def bilinear_interpolate(map_tensor, uv):
    """Performs bilinear interpolation on a 2D tensor at coordinates (u, v) [G]."""
    u, v = uv
    u0, v0 = int(np.floor(u)), int(np.floor(v))
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    u0, u1 = np.clip(u0, 0, map_tensor.shape[1]-1), np.clip(u1, 0, map_tensor.shape[1]-1)
    v0, v1 = np.clip(v0, 0, map_tensor.shape[0]-1), np.clip(v1, 0, map_tensor.shape[0]-1)
    top = (1 - du) * map_tensor[v0, u0] + du * map_tensor[v0, u1]
    bottom = (1 - du) * map_tensor[v1, u0] + du * map_tensor[v1, u1]
    return (1 - dv) * top + dv * bottom

def cross_entropy_loss(preds, targets):
    """Computes the standard cross-entropy loss between predictions and targets [G]."""
    return -sum(targets * np.log(preds + 1e-8))

def optimize_model(model, loss):
    """Performs a gradient descent step on the model parameters [G]."""
    model.zero_grad()
    loss.backward()
    model.step()
```

### Parameters and Edge Cases
The update interval $N$ specifies the frequency at which pseudo maps are regenerated and is not given in the sources [G]. The novel view count $N^+$ is set to 60 in the source experiments [S1]. CSE relies on the Regularized Semantic Rendering (RSR) method to refine the maps, and without RSR the pseudo maps may retain noise [S1]. 2D CLIP models inherently struggle to maintain consistent object identities across diverse perspectives, leading to view-inconsistent relevancy maps that challenge multi-view consistent rendering [S1].

## Operating characteristics
Time complexity adds overhead to the training loop due to the rendering of pseudo maps and the synthesis of novel views, but the exact scaling is not given in the sources [G]. Memory complexity requires storing the pseudo maps for all training and novel views, which is not given in the sources [G]. Strengths include significantly reducing view-inconsistent semantic classes (e.g., floor vs. rug) by leveraging 3D consistency and improving multi-view semantic ambiguity [S1]. The method should be used when training semantic NeRFs with open-vocabulary capabilities where view consistency is critical [S1].

## Background
CSE was proposed in the context of OV-NeRF (Open-Vocabulary Neural Radiance Fields) to address the limitations of using 2D CLIP models for semantic supervision [S1]. The authors, Guibiao Liao, Zhenyu Bao, Kaichen Zhou, Kanglin Liu, and Qing Li, published this work in IEEE Transactions on Circuits and Systems for Video Technology in 2024 [S1]. The method builds on the observation that 2D CLIP struggles with cross-view consistency, a problem exacerbated in 3D reconstruction tasks [S1].

## Sources
[S1] OV-NeRF: Open-Vocabulary Neural Radiance Fields With Vision and Language Foundation Models for 3D Semantic Understanding, https://doi.org/10.1109/tcsvt.2024.3439737, fetched 2026-10-26
