# Warm-up stage

Also called: 3D Gaussian Initialization (Warm-up)

## Overview
The warm-up stage is a training adaptation that initializes 3D Gaussian parameters before optimizing more complex representations, such as 4D Gaussians for dynamic scenes [S2]. It solves convergence difficulties that arise when training dynamic models directly from sparse or absent Structure-from-Motion (SfM) points [S2]. Unlike standard initialization, it explicitly retains a subset of Gaussians in the dynamic component to relieve the optimization pressure on deformation networks [S2]. It is also cited as a general adaptation for improving distractor suppression in transient object removal tasks [S1].

## How it works
The method initializes a set of 3D Gaussians $\Gamma$ to serve as a stable prior for subsequent stages [S2].

**Inputs:**
*   Sparse point cloud (optional, from SfM) [S2].
*   Camera poses and image data [S2].
*   Configuration for warm-up iterations [S2].

**Outputs:**
*   Optimized 3D Gaussian set $\Gamma$ [S2].
*   Initial deformation field suggestions (if used in 4D-GS context) [S2].

**Data Structures:**
Not given in the sources [S2].

**Steps:**
1.  **Initialization:** Initialize $N$ Gaussians from SfM points if available, or randomly if SfM is absent [S2]. [G] If SfM is absent, initialize positions uniformly in the scene bounds or via random sampling within the camera frustum.
2.  **Dynamic Subset Selection:** Keep a subset of Gaussians in the dynamic part to release pressure from the deformation network [S2].
3.  **Optimization:** Optimize the parameters of $\Gamma$ using differentiable rendering losses [G]. The optimization learns proper 3D Gaussians $\Gamma$ [S2]. It suggests deformation fields that pay attention to the dynamic part [S2]. It avoids numeric errors in optimizing the Gaussian deformation network $\Delta$ [S2].
4.  **Stability Check:** Monitor loss convergence to ensure training stability [S2].

**Formulas:**
*   **Rendering:** The rendered image $I$ is computed by compositing the projected Gaussians:
    $$ I = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $\alpha_i$ is the alpha value of the $i$-th Gaussian in depth-sorted order [G].
*   **Loss:** Standard reconstruction loss:
    $$ \mathcal{L} = \mathcal{L}_{L1}(I, I_{target}) + \lambda \mathcal{L}_{SSIM}(I, I_{target}) $$
    [G]

**Parameters:**
*   Warm-up iterations, learning rate, and dynamic subset size are not given in the sources [S2].

**Edge Cases:**
*   **No SfM Points:** Direct training of 4D-GS without warm-up leads to convergence difficulty [S2].
*   **Numeric Errors:** Without warm-up, optimizing the deformation network $\Delta$ may cause numeric instability [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def warmup_stage(gaussians, data, config):
    # Initialize Gaussians from SfM points or random sampling [G]
    if data.sfm_points is not None:
        gaussians.positions = data.sfm_points.copy()
    else:
        gaussians.positions = np.random.uniform(config.scene_bounds.min, config.scene_bounds.max, (config.num_gaussians, 3))
    gaussians.scales = np.ones((config.num_gaussians, 3))
    gaussians.rotations = np.zeros((config.num_gaussians, 4))
    gaussians.rotations[:, 0] = 1.0
    gaussians.opacities = np.ones(config.num_gaussians)
    gaussians.colors = np.zeros((config.num_gaussians, 3))
    
    # Keep a subset of Gaussians in the dynamic part to release pressure [S2]
    gaussians.dynamic_mask = np.zeros(config.num_gaussians, dtype=bool)
    gaussians.dynamic_mask[:config.dynamic_subset_size] = True
    
    for iteration in range(config.warmup_iterations):
        # Differentiable rasterization of Gaussians [G]
        rendered = rasterize_gaussians(gaussians, data.cameras)
        
        # Standard reconstruction loss [G]
        loss = torch.mean(torch.abs(rendered - data.targets))
        
        # Standard gradient descent step [G]
        loss.backward()
        for key in ['positions', 'scales', 'rotations', 'opacities', 'colors']:
            if gaussians[key].grad is not None:
                gaussians[key] -= config.lr * gaussians[key].grad
                gaussians[key].grad.zero_()
        
        # Avoid numeric errors in deformation network [S2]
        pass
        
    return gaussians
```

## Subtopics

### 3D Gaussian Initialization (Warm-up)
A specific variant used in 4D Gaussian Splatting (4D-GS) when SfM points initialization is absent [S2]. It prevents convergence difficulty by optimizing 3D Gaussians before training 4D-GS directly [S2]. It keeps some 3D Gaussians in the dynamic part to release pressure from large deformation learning by 4D Gaussians, learns proper 3D Gaussians $\Gamma$, and suggests deformation fields to pay more attention to the dynamic part [S2]. It avoids numeric errors in optimizing the Gaussian deformation network $\Delta$ and keeps training stable [S2].

## Operating characteristics
*   **Performance Impact:** Training without the warm-up coarse stage yields PSNR 31.91 dB, SSIM 0.97, LPIPS 0.03, training time 7.5 mins, 79 FPS, and 18 MB storage [S2].
*   **Convergence:** Prevents convergence difficulty in dynamic scene rendering when SfM points are sparse or absent [S2].
*   **Stability:** Avoids numeric errors in the optimization of the deformation network [S2].
*   **Distractor Suppression:** As a general adaptation, it shows improvements in distractor suppression [S1].

## Background
The warm-up stage was introduced in the context of 4D Gaussian Splatting for real-time dynamic scene rendering [S2]. It addresses the challenge of initializing dynamic Gaussian representations without reliable static priors [S2]. It is also mentioned as one of several adaptations in SpotLessSplats for transient distractor suppression [S1].

## Sources
[S1] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
[S2] 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, https://doi.org/10.1109/cvpr52733.2024.01920, fetched 2026-10-26
