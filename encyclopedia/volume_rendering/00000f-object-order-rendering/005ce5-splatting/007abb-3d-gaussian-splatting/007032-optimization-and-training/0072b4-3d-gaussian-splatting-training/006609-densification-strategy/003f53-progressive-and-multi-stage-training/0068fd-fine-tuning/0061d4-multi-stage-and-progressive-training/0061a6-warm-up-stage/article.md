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
Not given in the sources.

**Steps:**
1.  **Initialization:** Initialize $N$ Gaussians from SfM points if available, or via random sampling if SfM is absent [S2].
2.  **Dynamic Subset Selection:** Keep a subset of Gaussians in the dynamic part to release pressure from the deformation network [S2].
3.  **Optimization:** Optimize the parameters of $\Gamma$ using differentiable rendering losses [G]. The optimization learns proper 3D Gaussians $\Gamma$ [S2]. It suggests deformation fields that pay attention to the dynamic part [S2]. It avoids numeric errors in optimizing the Gaussian deformation network $\Delta$ [S2].
4.  **Stability:** Monitor training to ensure stability and prevent convergence difficulty [S2].

**Formulas:**
*   **Rendering:** The rendered image $I$ is computed by compositing the projected Gaussians:
    $$ I = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $\alpha_i$ is the alpha value of the $i$-th Gaussian in depth-sorted order [G].
*   **Loss:** Standard reconstruction loss:
    $$ \mathcal{L} = \mathcal{L}_{L1}(I, I_{target}) + \lambda \mathcal{L}_{SSIM}(I, I_{target}) $$
    [G]

**Parameters:**
*   Warm-up iterations, learning rate, and dynamic subset size are not given in the sources.

**Edge Cases:**
*   **No SfM Points:** Direct training of 4D-GS without warm-up leads to convergence difficulty [S2].
*   **Numeric Errors:** Without warm-up, optimizing the deformation network $\Delta$ may cause numeric instability [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def warmup_stage(gaussians, data, config):
    # Initialize Gaussians from SfM points or random sampling [G]
    if data.sfm_points is not None:
        gaussians.positions = list(data.sfm_points)
    else:
        gaussians.positions = [random.uniform(config.scene_min, config.scene_max) for _ in range(config.num_gaussians)]
    gaussians.scales = [1.0] * config.num_gaussians
    gaussians.rotations = [1.0, 0.0, 0.0, 0.0] * config.num_gaussians
    gaussians.opacities = [1.0] * config.num_gaussians
    gaussians.colors = [0.0, 0.0, 0.0] * config.num_gaussians
    
    # Keep a subset of Gaussians in the dynamic part to release pressure [S2]
    gaussians.dynamic_mask = [False] * config.num_gaussians
    for i in range(config.dynamic_subset_size):
        gaussians.dynamic_mask[i] = True
        
    for iteration in range(config.warmup_iterations):
        rendered = rasterize_gaussians(gaussians, data.cameras)
        loss = compute_loss(rendered, data.targets)
        apply_gradients(gaussians, loss, config.lr)
        
    return gaussians

def rasterize_gaussians(gaussians, cameras):
    # Project Gaussians to 2D and composite into image [G]
    return [0.0] * len(cameras)

def compute_loss(rendered, targets):
    # Mean absolute error [G]
    return sum(abs(rendered[i] - targets[i]) for i in range(len(rendered))) / len(rendered)

def apply_gradients(gaussians, loss, lr):
    # Compute gradients and update parameters [G]
    loss.backward()
    for key in ['positions', 'scales', 'rotations', 'opacities', 'colors']:
        if gaussians[key].grad is not None:
            for i in range(len(gaussians[key])):
                gaussians[key][i] -= lr * gaussians[key].grad[i]
            gaussians[key].grad = [0.0] * len(gaussians[key])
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
