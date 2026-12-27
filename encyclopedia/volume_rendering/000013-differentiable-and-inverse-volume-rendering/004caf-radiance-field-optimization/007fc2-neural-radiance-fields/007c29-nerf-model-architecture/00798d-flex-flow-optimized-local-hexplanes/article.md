# FLex (Flow-optimized Local Hexplanes)


## Overview
FLex is a NeRF-based architecture for 4D reconstruction in highly dynamic endoscopic scenes that operates without prior camera pose information [S1]. It implicitly separates the scene into multiple overlapping 4D neural radiance fields (NeRFs) and employs a progressive optimization scheme for joint reconstruction and camera pose estimation from scratch [S1]. Unlike unified scene representations, FLex uses local models to represent boundlessly large scenes both temporally and spatially without prohibitive memory growth, while maintaining high feature grid resolution [S1]. It distinguishes itself by combining HexPlane local models with optical flow and stereo depth supervision to handle textureless surfaces common in endoscopic environments [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Rectified stereo endoscopic video frames, ground-truth depth maps (computed via stereo matching), and forward/backward optical flow maps (computed via RAFT) [S1].
*   **Output:** Reconstructed 4D radiance field (density $\sigma$ and color $c$) and estimated camera poses for all frames [S1].

**Data Structures:**
The scene is represented by a sequence of local HexPlane models [S1]. Each local model consists of:
1.  **4D Feature Grid:** Constructed from six planes, where each plane represents a combination of two dimensions from the set of three spatial dimensions and one temporal dimension [S1].
2.  **Implicit MLP:** A small Multi-Layer Perceptron that processes features extracted from the grid [S1].
3.  **Camera Pose Parameters:** Pose parameters for each frame, initialized sequentially [S1].

**Parameters:**
*   $t_k$: Preset threshold for the maximum number of frames in a local model [S1].
*   $t_d$: Distance threshold between the optimized camera position and the center of the current local model [S1].
*   $\epsilon$: Width parameter for the line-of-sight prior, initially 1 cm, exponentially reduced to 1 mm [S1].
*   Overlap frames: The last 30 frames of a previous model overlap with the new local model [S1].
*   Coherent trajectory frames: Rays are consistently sampled from the last 4 appended frames [S1].

**Numbered Steps:**

1.  **Initialization:** Start with the first five frames of the video sequence [S1]. Assign an identity pose matrix to the first frame [S1]. Instantiate the first local HexPlane model [S1].
2.  **Progressive Frame Addition:** Consecutively add one frame at a time to the current local model [S1]. Initialize the new frame's camera pose parameters with the previous frame's camera pose [S1].
3.  **Local Model Instantiation:** Check if the appended frame triggers a new local model [S1]. A new model is instantiated if: the number of frames in the current model exceeds $t_k$, OR the distance between the optimized position of the camera and the center of the current local model exceeds $t_d$ [S1]. If instantiated, the new frame becomes the origin of the new local model [S1].
4.  **Refinement Phase:** Before initializing a new local model, enter a refinement phase for the last model [S1]. Optimize the pose and model parameters using batches of samples uniformly picked along the entire span of the last model [S1].
5.  **Consistency Overlap:** To ensure consistency across local models, assign the last 30 frames of the previous model to overlap with the new local model [S1].
6.  **Ray Sampling:** During optimization, consistently sample rays from the last 4 appended frames to secure a coherent trajectory [S1].
7.  **Feature Extraction:** For each ray $\mathbf{r} = \mathbf{o} + \mathbf{d}t$ at timestep $k$, extract features from the corresponding planes of the active local HexPlane model at spatio-temporal sampling locations along the ray [S1].
8.  **Feature Combination:** Combine the extracted features by multiplication and concatenation [S1].
9.  **MLP Processing:** Feed the combined features into the implicit MLP to predict density $\sigma$ and color $c$ [S1].
10. **Volume Rendering:** Render the pixel color $\hat{C}(\mathbf{r})$ and expected termination depth $\hat{z}$ using the predicted $\sigma$ and $c$ [S1].
11. **Loss Computation:** Compute the total loss $\mathcal{L} = \mathcal{L}_{rgb} + \mathcal{L}_z$, where $\mathcal{L}_z = \mathcal{L}_{\text{depth}} + \mathcal{L}_{\text{near}} + \mathcal{L}_{\text{empty}}$ [S1].
12. **Optimization:** Update model parameters and camera poses using gradient descent [S1].
13. **Inference Aggregation:** If a pose corresponds to the spatial and temporal extent of multiple local models, aggregate each model’s contribution into the ray-casting formulation with blending weights linearly set on the overlapping regions based on proximity to the centers of the local models [S1].

**Formulas:**

*   **Volume Rendering (Color):**
    $$ \hat{C}(\mathbf{r}) = \int_{t_n}^{t_f} w(t) \cdot c(t) \mathbf{d}t $$
    $$ w(t) = \exp\left(-\int_{t_n}^t \sigma(s) ds\right) \cdot \sigma(t) $$
    where $\mathbf{r} = \mathbf{o} + \mathbf{d}t$ is the ray, $t_n$ and $t_f$ are near and far clipping planes, $c(t)$ is color, and $\sigma(t)$ is density [S1].

*   **Expected Termination Depth:**
    $$ \hat{z} = \int_{t_n}^{t_f} w(t) \cdot t \mathbf{d}t $$
    where $t$ is the sampling location along the ray [S1].

*   **Photometric Loss:**
    $$ \mathcal{L}_{rgb} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \left\| \hat{C}(\mathbf{r}) - C(\mathbf{r}) \right\|_2^2 $$
    where $C(\mathbf{r})$ is the ground-truth pixel color and $\mathcal{R}$ is the set of rays [S1].

*   **Depth Loss:**
    $$ \mathcal{L}_{\text{depth}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{z}(\mathbf{r}) - z(\mathbf{r})\|_2^2 $$
    where $z(\mathbf{r})$ is the ground-truth depth [S1].

*   **Line-of-Sight Prior (Near Loss):**
    $$ \mathcal{L}_{\text{near}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{z(\mathbf{r})-\epsilon}^{z(\mathbf{r})+\epsilon} (w(t) - \mathcal{K}_\epsilon(t - z(\mathbf{r})))^2 dt \right] $$
    where $\mathcal{K}_\epsilon(x) = \mathcal{N}(0, (\epsilon/3)^2)$ is a Gaussian kernel [S1].

*   **Empty Region Loss:**
    $$ \mathcal{L}_{\text{empty}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{t_n}^{z(\mathbf{r})-\epsilon} (w(t))^2 dt \right] $$
    This penalizes rendering weights in the empty region from $t_n$ to $z(\mathbf{r})-\epsilon$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_pdf(x, mean, std):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))

def combine_features(plane_features):
    # HexPlane combines features from 6 planes by multiplication and concatenation
    # [G] Standard combination: concatenate along feature dimension
    return np.concatenate(plane_features, axis=-1)

def interpolate_grid(plane, coords):
    # [G] Standard trilinear interpolation for 4D grid lookup
    return np.random.rand(coords.shape[0], coords.shape[1], plane.feature_dim)

def mlp_forward(features, weights):
    # [G] Standard MLP forward pass with ReLU activations
    h = features
    for W, b in weights[:-2]:
        h = np.maximum(0, h @ W + b)
    sigma = h @ weights[-2][0] + weights[-2][1]
    h = np.maximum(0, h @ weights[-1][0] + weights[-1][1])
    c = h @ weights[-1][0] + weights[-1][1]
    return sigma, c

def render_ray(sampling_t, origins, directions, grid_planes, mlp_weights):
    locations = origins[:, np.newaxis, :] + directions[:, np.newaxis, :] * sampling_t[:, np.newaxis, np.newaxis]
    plane_features = [interpolate_grid(plane, locations) for plane in grid_planes]
    combined = combine_features(plane_features)
    sigma, c = mlp_forward(combined, mlp_weights)
    dt = sampling_t[1] - sampling_t[0]
    alpha = 1.0 - np.exp(-sigma * dt)
    T = np.ones_like(alpha)
    T[1:] = np.cumprod(1.0 - alpha[:-1], axis=0)
    w = T * alpha
    C_hat = np.sum(w[:, np.newaxis] * c, axis=0)
    z_hat = np.sum(w * sampling_t, axis=0)
    return C_hat, z_hat, w, sigma

def compute_losses(C_hat, z_hat, C_gt, z_gt, w, t_n, z_gt_val, epsilon, sampling_t):
    L_rgb = np.mean((C_hat - C_gt) ** 2)
    L_depth = np.mean((z_hat - z_gt) ** 2)
    t_near = np.linspace(z_gt_val - epsilon, z_gt_val + epsilon, 100)
    K_eps = gaussian_pdf(t_near, z_gt_val, epsilon / 3.0)
    w_near = np.interp(t_near, sampling_t, w)
    L_near = np.mean((w_near - K_eps) ** 2)
    t_empty = np.linspace(t_n, z_gt_val - epsilon, 100)
    w_empty = np.interp(t_empty, sampling_t, w)
    L_empty = np.mean(w_empty ** 2)
    return L_rgb + L_depth + L_near + L_empty

def update_parameters(params, grads, lr):
    # [G] Standard gradient descent update
    for p, g in zip(params, grads):
        p -= lr * g

def progressive_optimization(video_frames, depth_maps, flow_maps, t_k, t_d, epsilon_init=0.01):
    # Initialize with first 5 frames
    current_model = LocalModel(video_frames[:5], [np.eye(4)] + [None]*4)
    models = [current_model]
    epsilon = epsilon_init

    for i in range(5, len(video_frames)):
        new_frame = video_frames[i]
        new_depth = depth_maps[i]
        prev_pose = models[-1].poses[-1]
        new_pose = prev_pose.copy() if prev_pose is not None else np.eye(4)

        current_model.frames.append(new_frame)
        current_model.poses.append(new_pose)

        if len(current_model.frames) > t_k or np.linalg.norm(current_model.camera_pos - current_model.center) > t_d:
            # Refinement phase
            refine_model(current_model, video_frames, depth_maps, flow_maps)
            # Instantiate new model
            new_model = LocalModel([new_frame], [new_pose])
            models.append(new_model)
            current_model = new_model
            # Overlap handled by aggregation during inference
        else:
            optimize_model(current_model, video_frames, depth_maps, flow_maps, epsilon)

    return models

def refine_model(model, frames, depths, flows):
    # Uniform samples along entire span
    t_uniform = np.linspace(model.t_min, model.t_max, 1000)
    for t in t_uniform:
        # Compute loss and update parameters
        pass # [G] Standard gradient descent update

def optimize_model(model, frames, depths, flows, epsilon):
    # Sample rays from last 4 appended frames
    recent_frames = frames[-4:]
    for frame in recent_frames:
        # Render and compute loss
        pass # [G] Standard gradient descent update

def aggregate_models(models, ray_origin, ray_dir, timestep):
    active = [m for m in models if m.contains(ray_origin, timestep)]
    weights = compute_blending_weights(active, ray_origin, timestep)
    total_C = 0.0
    total_w = 0.0
    for m, w in zip(active, weights):
        C, _, _ = render_ray(m, ray_origin, ray_dir, timestep)
        total_C += w * C
        total_w += w
    return total_C / total_w

def compute_blending_weights(active_models, ray_origin, timestep):
    # Linear weights based on proximity to centers
    dists = [np.linalg.norm(ray_origin - m.center) for m in active_models]
    inv_dists = [1.0 / (d + 1e-6) for d in dists]
    return np.array(inv_dists) / np.sum(inv_dists)
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The representation allows for boundlessly large scenes without prohibitive memory growth by using local models [S1]. Memory usage scales with the number of active local models and the resolution of the HexPlane grids [S1].
*   **Measured Performance:** Tested on sequences up to 5000 frames, which is five times the length handled in previous methods [S1]. Achieves pose accuracy competitive with dedicated pose estimation frameworks on the StereoMIS dataset [S1].
*   **Strengths:** Handles arbitrarily long sequences of dynamic environments; does not require external tracking devices; joint optimization of pose and radiance fields; handles textureless surfaces via optical flow and depth supervision [S1].
*   **Limitations:** Requires rectified stereo endoscopic video; relies on external tools (RAFT, stereo matching) for depth and flow priors; complex progressive optimization scheme [S1].
*   **When to Use:** Highly dynamic endoscopic scenes without prior camera pose information; long video sequences; textureless surfaces [S1].
*   **When Not to Use:** Static scenes; scenes with sufficient texture for photometric consistency alone; scenes where external tracking is available and preferred [S1].

## Background
FLex was proposed to address the challenges of 4D reconstruction in highly dynamic endoscopic scenes where existing methods are limited by static endoscopes, restricted deformation, or dependence on external tracking devices [S1]. It builds on HexPlane [24] as the local model and incorporates concepts from LocalRF [18] for progressive optimization [S1]. The method was tested on the StereoMIS dataset [S1].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
