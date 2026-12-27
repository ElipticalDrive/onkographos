# QuickSplat


## Overview
QuickSplat is a method for fast 3D surface reconstruction of large indoor scenes from multi-view images that combines three learned data prior networks (initializer, densifier, optimizer) in an iterative densification-optimization loop to accelerate convergence and improve geometry in under-observed regions [S1]. It differs from standard 3D Gaussian Splatting (3DGS) and its variants like [2DGS](8442-2d-gaussian-splatting.md) or [SuGaR](8442-2d-gaussian-splatting.md) by replacing heuristic-based densification and gradient descent with learned networks that jointly predict new Gaussians and update vectors, thereby removing heuristics and handling textureless regions better [S1]. Unlike methods relying solely on photometric errors, QuickSplat leverages learned geometry priors to reconstruct flat wall structures and object details in large-scale indoor environments [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Posed multi-view images and a Structure-from-Motion (SfM) point cloud [S1].
*   **Output:** A set of 2D Gaussian primitives $G$ representing the scene, from which a mesh surface is extracted via TSDF fusion of rendered depth maps [S1].

**Data Structures:**
The scene is discretized into a sparse set of 3D voxels of size $v_d$ [S1]. Each voxel is assigned a latent feature vector $f \in \mathbb{R}^{64}$ [S1].
*   **Voxel Grid:** Sparse 3D grid [S1].
*   **Latent Feature:** $\mathbb{R}^{64}$ per voxel [S1].
*   **Gaussian Primitives:** Decoded from voxel features using a small MLP, with $v_g$ Gaussians predicted per voxel [S1].

**Parameters:**
*   $v_d = 4\text{cm}$: Voxel dimension size [S1].
*   $v_g = 2$: Number of Gaussians predicted per voxel [S1].
*   $s = 20\text{K}$: Scaling factor for the number of voxels added in importance sampling [S1].
*   $T = 5$: Number of timesteps for the densification-optimization loop [S1].
*   Learning rate: $10^{-4}$ [S1].
*   Gradient accumulation: Gradients $\nabla G$ are accumulated from 100 training images in each iteration [S1].

**Decoding Gaussian Attributes:**
Voxel latent features are decoded into Gaussian primitives using a small MLP. Different activation functions are used for each attribute [S1]:
1.  **Position ($g_c$):** Relative to voxel center $v_c$:
    $$g_c = v_c + R (2 \sigma(x) - 1)$$
    where $R=4v_d$ is the radius around the voxel, $\sigma$ is the sigmoid function, and $x$ is the MLP output for position [S1].
2.  **Opacity ($g_o$):** Defined as the occupancy output after the last upsampling layer of the network. This allows rendering losses to backpropagate to upsampling layers [S1].
3.  **Scale:** Converted using the softplus function [S1].
4.  **Color:** Converted using the sigmoid function [S1].
5.  **Rotation:** Normalized quaternion vector [S1].

**Network Architectures:**
1.  **Initializer Network ($\theta_I$):** Takes SfM points as input. Uses sparse 3D convolutions in an encoder-decoder architecture. Dense CNN blocks are used in the bottleneck followed by upsampling layers to increase voxel density. An occupancy head acts as a threshold to determine if a voxel should be allocated in the next higher resolution [S1].
2.  **Densifier Network ($\theta_D$):** Predicts additional voxel features in free space. Uses an encoder-decoder architecture similar to the initializer but with **no** dense blocks in the bottleneck to constrain growth to neighbors [S1]. Inputs include current Gaussians $G_t$, gradients $\nabla G_t$, and timestep $t$ [S1].
3.  **Optimizer Network ($\theta_O$):** Uses a sparse 3D UNet architecture. Inputs are latent voxel features $G_t$ and their gradients $\nabla G_t$. It predicts an update vector $\Delta G_t$ normalized to $[-1, 1]$ [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Discretize scene into sparse 3D voxels of size $v_d$ [S1].
    *   Assign latent feature $f \in \mathbb{R}^{64}$ to each voxel [S1].
    *   Run Initializer Network $\theta_I$ on SfM points to predict initial voxel features [S1].
    *   Decode voxel features into initial Gaussians $G_0$ [S1].

2.  **Iterative Densification-Optimization Loop (for $t = 0$ to $T-1$):**
    *   **Render and Gradient:** Render current Gaussians $G_t$ using all training images. Compute rendering gradients $\nabla G_t$ accumulated from 100 training images [S1].
    *   **Densification:**
        *   Run Densifier Network $\theta_D$ with inputs $G_t, \nabla G_t, t$ to predict additional voxel features $\hat{G}_t$ [S1].
        *   **Importance Sampling:** Select a subset of new Gaussians for densification. Sample weighted by occupancy predictions of upsampled voxels (interpreted as opacity). The number of voxels $n(t)$ added in iteration $t$ is:
            $$n(t) = s / 2^t$$
            where $s=20\text{K}$ [S1].
        *   Let $\bar{G}_t = G_t \cup \hat{G}_t$ be the concatenated set of existing and novel voxel features [S1].
        *   Initialize the gradient of novel voxels to zeros to obtain $\nabla \bar{G}_t$ [S1].
    *   **Optimization:**
        *   Run Optimizer Network $\theta_O$ with inputs $\bar{G}_t, \nabla \bar{G}_t, t$ to predict update vector $\Delta \bar{G}_t$ [S1].
        *   Update voxel features: $G_{t+1} = \bar{G}_t + \Delta \bar{G}_t$ [S1].

3.  **Post-Training (Optional):**
    *   Run 2000 steps of standard gradient descent without adaptive density control to refine Gaussians [S1].

4.  **Surface Extraction:**
    *   Render depth maps from all training views using the final Gaussians [S1].
    *   Run TSDF fusion on these depth maps to extract the mesh surface [S1].

**Loss Functions:**
*   **Rendering Loss ($\mathcal{L}_c$):**
    $$\mathcal{L}_c(x) = 0.8 || c(x) - C ||_1 + 0.2 (1 - \text{SSIM}(c(x), C))$$
    where $c(x)$ is rendered color, $C$ is observed image color [S1].
*   **Alpha Blending:**
    $$c(x) = \sum_{i \in \mathcal{N}} c_i \alpha_i T_i, \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$$
    where $\alpha_i = o_i g_i^{2D}(u(x))$ is opacity times 2D Gaussian value at intersection $u(x)$ [S1].
*   **Normal Loss ($\mathcal{L}_n$):**
    $$\mathcal{L}_n = 1 - \mathbf{n}_g^T \mathbf{n}_m$$
    where $\mathbf{n}_g$ is per-Gaussian normal and $\mathbf{n}_m$ is mesh normal [S1].
*   **Initializer Total Loss:**
    $$L(\theta_I) = \mathcal{L}_c + \mathcal{L}_d + \mathcal{L}_{occ} + 0.01\mathcal{L}_n + 10\mathcal{L}_{dist}$$
    where $\mathcal{L}_d$ is depth loss, $\mathcal{L}_{occ}$ is occupancy loss (binary cross-entropy on voxel occupancy before upsampling), and $\mathcal{L}_{dist}$ is distortion loss [S1].
*   **Optimizer Total Loss:**
    $$L(\theta_O) = \mathcal{L}_c + \mathcal{L}_d + 10\mathcal{L}_{dist}$$
    Calculated on updated features $G_{t+1}$. Loss gradients are detached for subsequent timesteps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def quicksplat(sfm_points, images, voxel_size=0.04, gaussians_per_voxel=2, s=20000, timesteps=5):
    # 1. Initialization
    voxels = {}
    for p in sfm_points:
        idx = tuple(int(coord // voxel_size) for coord in p)
        if idx not in voxels:
            voxels[idx] = {'center': [coord * voxel_size for coord in idx], 'feature': [0.0] * 64}
            
    # Initializer Network: sparse 3D conv encoder-decoder, dense bottleneck, upsampling, occupancy head [S1]
    voxels = forward_pass(initializer_network, sfm_points, voxels)
    gaussians = decode_gaussians(voxels, voxel_size, gaussians_per_voxel)
    
    for t in range(timesteps):
        # Render and Gradient: accumulate gradients from 100 training images [S1]
        gradients = accumulate_gradients(gaussians, images[:100])
        
        # Densification: predict additional voxel features [S1]
        new_voxels = forward_pass(densifier_network, voxels, gradients, t)
        
        # Importance Sampling: select subset weighted by occupancy (opacity) [S1]
        n_t = s / (2 ** t)
        selected_new = importance_sample(new_voxels, n_t)
        
        # Concatenate and initialize gradients for new voxels to zeros [S1]
        combined_voxels = voxels.copy()
        combined_voxels.update(selected_new)
        combined_gradients = gradients.copy()
        for k in selected_new:
            combined_gradients[k] = [0.0] * 64
            
        # Optimization: sparse 3D UNet predicting update vector normalized to [-1, 1] [S1]
        update = forward_pass(optimizer_network, combined_voxels, combined_gradients, t)
        for k in combined_voxels:
            combined_voxels[k]['feature'] = [a + b for a, b in zip(combined_voxels[k]['feature'], update[k]['feature'])]
        voxels = combined_voxels
        
        # Detach loss gradients for subsequent timesteps [S1]
        detach_loss_gradients()
        
    # Post-Training (Optional): 2000 steps of gradient descent without adaptive density control [S1]
    # gaussians = gradient_descent_refinement(gaussians, images, steps=2000)
    
    # Surface Extraction: render depth maps and run TSDF fusion [S1]
    depth_maps = render_depth_maps(gaussians, images)
    mesh = tsdf_fusion(depth_maps)
    return mesh

def decode_gaussians(voxels, voxel_size, gaussians_per_voxel):
    gaussians = []
    for v in voxels.values():
        for _ in range(gaussians_per_voxel):
            # Position: v_c + R(2*sigmoid(x) - 1), R=4*voxel_size [S1]
            pos = [v['center'][d] + 4*voxel_size * (2 * sigmoid(v['feature'][d]) - 1) for d in range(3)]
            opacity = v['occupancy'] # Occupancy after last upsampling layer [S1]
            scale = softplus(v['feature'][3])
            color = sigmoid(v['feature'][4:7])
            rotation = normalize_quaternion(v['feature'][7:11])
            gaussians.append({'pos': pos, 'opacity': opacity, 'scale': scale, 'color': color, 'rotation': rotation})
    return gaussians

def accumulate_gradients(gaussians, images_subset):
    gradients = {}
    for img in images_subset:
        grad = compute_rendering_gradients(gaussians, img)
        for k in grad:
            gradients[k] = [a + b for a, b in zip(gradients.get(k, [0.0]*64), grad[k])]
    return gradients

def importance_sample(voxels, n_t):
    scores = [v['occupancy'] for v in voxels.values()]
    indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_t]
    return {k: v for i, k in enumerate(voxels.keys()) if i in indices}

def forward_pass(network, *args):
    # Applies the specified network architecture (encoder-decoder, UNet, etc.) to inputs [S1]
    # Returns updated voxel features or predictions [S1]
    pass

def compute_rendering_gradients(gaussians, image):
    # Renders image using alpha blending: c(x) = sum(c_i * alpha_i * T_i), T_i = prod(1 - alpha_j) [S1]
    # alpha_i = o_i * g_i^2D(u(x))
    # Returns gradients of loss w.r.t. voxel features [G]
    return {k: [0.0] * 64 for k in voxels.keys()}

def sigmoid(x): return 1 / (1 + math.exp(-x))
def softplus(x): return math.log(1 + math.exp(x))
def normalize_quaternion(q): return q / math.sqrt(sum(c**2 for c in q))
def detach_loss_gradients(): pass # Detaches gradients for subsequent timesteps [S1]
def render_depth_maps(gaussians, images): return [] # Standard rendering [G]
def tsdf_fusion(depth_maps): return [] # Standard TSDF fusion [G]
```

## Operating characteristics
*   **Time Complexity:** QuickSplat accelerates optimization runtime by 8x compared to baselines (SuGaR, 2DGS, PGSR) [S1]. On ScanNet++ test scenes, runtime is 26s (w/o opt) and 124s (w/ opt), compared to >10h for MonoSDF and 973s-3130s for baselines [S1].
*   **Memory Complexity:** The method uses a sparse voxel grid [S1]. The total number of parameters in the networks is ~68M [S1]. Importance sampling controls the number of new voxels added per iteration, with $n(t) = s/2^t$ and $s=20\text{K}$, reducing memory usage over time [S1].
*   **Measured Performance:** On ScanNet++ dataset, QuickSplat achieves a depth error reduction of 48% compared to state-of-the-art methods [S1]. Accuracy (Acc 2cm) is 0.5783 (w/ opt) vs 0.5263 (w/o opt) vs 0.4021 (2DGS) vs 0.4795 (GS2Mesh) vs 0.6027 (PGSR) vs 0.4028 (SuGaR) vs 0.5774 (MonoSDF) [S1]. Chamfer distance is 0.1347 (w/ opt) [S1].
*   **Strengths:** Fast convergence and 8x runtime acceleration compared to baselines [S1]. Handles textureless regions better than photometric-only methods like SuGaR and 2DGS [S1]. Preserves fine details better than monocular methods like MonoSDF [S1]. Avoids domain gap artifacts of GS2Mesh [S1].
*   **Limitations:** Struggles with mirror reflections (photometric loss encourages reconstructing reflected geometry behind mirrors, leading to noisy artifacts) [S1]. Assumes static environments (cannot reconstruct dynamic scenes) [S1]. Does not reconstruct in real-time [S1]. Holes in surface reconstruction may not be filled by the optimizer alone because it only moves Gaussians around voxel centers and never allocates new voxels [S1]. Rendering loss does not backpropagate to empty voxels, providing no signal for densification in empty regions [S1].

## Background
QuickSplat was introduced by Yueh-Cheng Liu, Lukas Höllein, Matthias Nießner, and Angela Dai from the Technical University of Munich [S1]. The paper "QuickSplat: Fast 3D Surface Reconstruction via Learned Gaussian Initialization" was published on arXiv (arXiv:2505.05591v2) on 10 Aug 2025 [S1]. It builds on 2D Gaussian Splatting (2DGS) [26] and integrates learned priors from data, similar to approaches like SGNN [15] and G3R [11], but applies them to Gaussian primitives for surface reconstruction [S1]. It is trained and evaluated on the ScanNet++ dataset [55], utilizing 902 indoor scenes for training [S1].

## Sources
[S1] QuickSplat: Fast 3D Surface Reconstruction via Learned Gaussian Initialization, https://doi.org/10.1109/ICCV51701.2025.02585, fetched 2026-10-29
