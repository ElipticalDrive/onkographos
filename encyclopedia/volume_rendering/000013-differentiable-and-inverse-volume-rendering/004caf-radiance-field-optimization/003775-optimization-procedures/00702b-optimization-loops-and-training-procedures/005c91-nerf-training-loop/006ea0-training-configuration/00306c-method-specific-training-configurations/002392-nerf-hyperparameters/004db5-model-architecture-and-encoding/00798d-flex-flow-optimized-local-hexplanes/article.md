# FLex (Flow-optimized Local Hexplanes)
## Overview
FLex (Flow-optimized Local Hexplanes) is a NeRF-based architecture for 4D reconstruction in highly dynamic endoscopic scenes that operates without prior camera pose information [S1]. It solves the problem of jointly optimizing camera poses and scene geometry from scratch for arbitrarily long, dynamic video sequences by implicitly separating the scene into multiple overlapping local 4D neural radiance fields (NeRFs) [S1]. Unlike unified scene representations, FLex employs a progressive optimization scheme with local HexPlane models, allowing it to handle boundlessly large spatio-temporal domains without prohibitive memory growth while maintaining a high feature grid resolution [S1].

## How it works
FLex combines a local explicit-implicit representation (HexPlane) with a progressive training loop and multi-modal supervision (photometric, depth, and optical flow) to reconstruct dynamic scenes and estimate poses simultaneously [S1].

### Inputs and Outputs
*   **Inputs:** A rectified stereo endoscopic video sequence. Ground-truth data includes RGB images, depth maps (estimated via RAFT), and forward/backward optical flow (estimated via RAFT) [S1]. No prior camera poses are provided.
*   **Outputs:** A set of overlapping local 4D radiance fields and a coherent camera trajectory (pose matrices for each frame) [S1].

### Data Structures

#### Local HexPlane Model
Each local model represents a spatio-temporal volume using an explicit 4D feature grid and an implicit MLP [S1].
*   **Feature Grid:** Constructed from six planes, where each plane represents a combination of two dimensions from the three spatial dimensions ($x, y, z$) and one temporal dimension ($t$) [S1]. The exact resolution is not given in the sources, but the method maintains a high feature grid resolution [S1].
*   **MLP:** A small MLP takes the combined features from the planes as input and outputs volume density $\sigma$ and color $c$ [S1].

#### Progressive Optimization State
*   **Local Models:** A list of active local HexPlane models [S1].
*   **Camera Poses:** A list of pose matrices $P_k$ for each frame $k$ [S1].
*   **Thresholds:**
    *   $t_k$: Preset threshold for the maximum number of frames in a local model [S1].
    *   $t_d$: Distance threshold between the optimized camera position and the center of the current local model [S1].
    *   $\epsilon$: Width parameter for the Gaussian kernel in $\mathcal{L}_{\text{near}}$, initially 1 cm, exponentially reduced to 1 mm [S1].

### Numbered Steps

1.  **Initialization:**
    *   Start with the first five frames of the video sequence [S1].
    *   Instantiate the first local HexPlane model [S1].
    *   Assign the first frame's camera pose an identity matrix [S1].
    *   Initialize camera poses for frames 2-5 using the previous frame's pose [S1].

2.  **Progressive Frame Addition:**
    *   Consecutively add one frame at a time to the optimization [S1].
    *   Initialize the new frame's camera pose parameters with the previous frame's camera pose [S1].
    *   Sample rays from the last four appended frames to secure a coherent trajectory during optimization [S1].

3.  **Local Model Management:**
    *   Check if the appended frame increases the number of frames in the current local model above $t_k$ OR if the distance between the optimized camera position and the center of the current local model exceeds $t_d$ [S1].
    *   If either condition is met:
        *   Enter a **refinement phase** for the last model: Optimize pose and model parameters using batches of samples uniformly picked along its entire span [S1].
        *   Instantiate a **new local model**.
        *   Set the current frame as the origin of the new local model [S1].
        *   Assign the last thirty frames of the previous model to overlap with the new local model to ensure consistency [S1].

4.  **Feature Extraction and Rendering (Per Ray):**
    *   For a ray $\mathbf{r} = \mathbf{o} + \mathbf{d}t$ at timestep $k$, determine the active local model(s) based on the ray's spatio-temporal extent [S1].
    *   **Sampling:** Sample points $t$ along the ray between $[t_n, t_f]$ [S1].
    *   **Grid Lookup:** For each sampling location, extract features from the six planes of the HexPlane grid [S1].
    *   **Feature Combination:** Combine features from the planes by multiplication and concatenation [S1].
    *   **MLP Forward Pass:** Feed combined features into the MLP to obtain density $\sigma(t)$ and color $c(t)$ [S1].
    *   **Volume Rendering:** Calculate the predicted color $\hat{C}(\mathbf{r})$ and expected termination depth $\hat{z}$ using discrete approximations of the integrals [S1]:
        $$ \hat{C}(\mathbf{r}) = \sum_{i} w_i \cdot c_i, \quad w_i = \exp\left(-\sum_{j < i} \sigma_j \Delta t_j\right) \cdot \sigma_i \Delta t_i $$
        $$ \hat{z} = \sum_{i} w_i \cdot t_i $$
        where $w(t)$ is the rendering weight [S1].

5.  **Loss Calculation:**
    *   Compute the total loss $\mathcal{L} = \mathcal{L}_{rgb} + \mathcal{L}_z + \mathcal{L}_{flow}$ (optical flow loss is incorporated but not explicitly detailed in the provided notes) [S1].
    *   **Photometric Loss ($\mathcal{L}_{rgb}$):**
        $$ \mathcal{L}_{rgb} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \left\| \hat{C}(\mathbf{r}) - C(\mathbf{r}) \right\|_2^2 \quad (3) $$
        where $C(\mathbf{r})$ is the ground-truth pixel color [S1].
    *   **Geometric Regularizers ($\mathcal{L}_z$):** Composed of depth loss and line-of-sight priors [S1].
        $$ \mathcal{L}_z := \mathcal{L}_{\text{depth}} + \mathcal{L}_{\text{near}} + \mathcal{L}_{\text{empty}} $$
    *   **Depth Loss ($\mathcal{L}_{\text{depth}}$):**
        $$ \mathcal{L}_{\text{depth}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{z}(\mathbf{r}) - z(\mathbf{r})\|_2^2 \quad (4) $$
        where $z(\mathbf{r})$ is the ground-truth depth [S1].
    *   **Near Loss ($\mathcal{L}_{\text{near}}$):** Ensures rendering weights $w(t)$ around the true depth $z(\mathbf{r})$ follow a Gaussian distribution $\mathcal{K}_\epsilon$ [S1].
        $$ \mathcal{L}_{\text{near}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{z(\mathbf{r})-\epsilon}^{z(\mathbf{r})+\epsilon} (w(t) - \mathcal{K}_\epsilon(t - z(\mathbf{r})))^2 dt \right] \quad (5) $$
        where $\mathcal{K}_\epsilon(x) = \mathcal{N}(0, (\epsilon/3)^2)$ [S1].
    *   **Empty Loss ($\mathcal{L}_{\text{empty}}$):** Penalizes rendering weights in the empty region (from $t_n$ to $z(\mathbf{r})-\epsilon$) to push them toward zero [S1].
        $$ \mathcal{L}_{\text{empty}} = \mathbb{E}_{\mathbf{r} \sim \mathcal{D}} \left[ \int_{t_n}^{z(\mathbf{r})-\epsilon} (w(t))^2 dt \right] $$
        (Formula truncated in source, but intent is clear: L2 penalty on weights in empty space) [S1].

6.  **Inference Aggregation:**
    *   If a pose corresponds to the spatial and temporal extent of multiple local models, aggregate each model’s contribution into the ray-casting formulation [S1].
    *   Blending weights are linearly set on the overlapping regions based on the proximity to the centers of the local models [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_rendering_weights(sigma, dt):
    """Computes discrete rendering weights w_i = exp(-sum_{j<i} sigma_j * dt_j) * sigma_i * dt_i."""
    alpha = 1.0 - np.exp(-sigma * dt)
    T = np.exp(-np.cumsum(sigma * dt))
    return T * alpha

def compute_near_loss(weights, t_samples, depth_gt, epsilon):
    """Computes L_near: integral of (w(t) - K_eps(t-z))^2 near depth_gt."""
    mask = np.abs(t_samples - depth_gt) <= epsilon
    kernel = np.exp(-0.5 * ((t_samples[mask] - depth_gt) / (epsilon / 3))**2)
    return np.mean((weights[mask] - kernel)**2)

def compute_empty_loss(weights, t_samples, depth_gt, epsilon, t_n):
    """Computes L_empty: integral of w(t)^2 in empty region [t_n, z-eps]."""
    mask = (t_samples >= t_n) & (t_samples <= depth_gt - epsilon)
    return np.mean(weights[mask]**2)

def compute_blend_weight(model, ray_o, ray_d):
    """Computes linear blending weight based on proximity to model center."""
    # Linear weighting based on distance to model center along ray
    return 1.0

def get_active_models(local_models, ray_o, ray_d, timestep_k):
    """Returns models whose spatio-temporal extent covers the ray."""
    return [m for m in local_models if m.contains_ray(ray_o, ray_d, timestep_k)]

class HexPlaneGrid:
    def __init__(self):
        # 6 planes representing combinations of 2 dims from 3 spatial + 1 temporal
        self.planes = [np.zeros((H, W, C)) for _ in range(6)]
    def extract_features(self, ray_o, ray_d, t_n, t_f, timestep_k):
        # Sample points along ray, lookup features on 6 planes
        # Returns features for each sampling point
        pass

class SmallMLP:
    def __init__(self):
        pass
    def forward(self, features):
        # Outputs density sigma and color c
        return sigma, color

class LocalHexPlane:
    def __init__(self, origin_frame_idx):
        self.origin_frame_idx = origin_frame_idx
        self.frames = [origin_frame_idx]
        self.grid = HexPlaneGrid()
        self.mlp = SmallMLP()
        self.poses = {origin_frame_idx: np.eye(4)}

    def add_frame(self, frame_idx, pose):
        self.frames.append(frame_idx)
        self.poses[frame_idx] = pose

    def refine(self, dataset):
        # Optimize pose and model parameters with batches of samples 
        # uniformly picked along its entire span
        for batch in dataset.uniform_sample(self.frames):
            loss = compute_loss(batch, self)
            loss.backward()
            # Update parameters

    def render_ray(self, ray_o, ray_d, t_n, t_f, timestep_k):
        features = self.grid.extract_features(ray_o, ray_d, t_n, t_f, timestep_k)
        combined = combine_features(features)
        sigma, color = self.mlp(combined)
        dt = t_samples[1:] - t_samples[:-1]
        dt = np.append(dt, dt[-1])
        weights = compute_rendering_weights(sigma, dt)
        color_pred = np.sum(weights * color, axis=0)
        depth_pred = np.sum(weights * t_samples, axis=0)
        return color_pred, depth_pred, weights

class FLex:
    def __init__(self, video_sequence):
        self.video = video_sequence
        self.local_models = []
        self.current_model = None
        self.epsilon = 0.01 # 1 cm
        self.init_first_five_frames()

    def init_first_five_frames(self):
        self.current_model = LocalHexPlane(origin_frame_idx=0)
        self.current_model.poses[0] = np.eye(4)
        for i in range(1, 5):
            self.current_model.poses[i] = self.current_model.poses[i-1]
        self.local_models.append(self.current_model)

    def add_frame(self, frame_idx):
        prev_pose = self.current_model.poses[frame_idx - 1]
        self.current_model.add_frame(frame_idx, prev_pose)
        num_frames = len(self.current_model.frames)
        cam_pos = self.current_model.poses[frame_idx][:3, 3]
        model_center = self.current_model.origin_position
        if num_frames > t_k or np.linalg.norm(cam_pos - model_center) > t_d:
            self.refine_and_switch(frame_idx)
        else:
            self.optimize_current(frame_idx)

    def refine_and_switch(self, new_frame_idx):
        self.current_model.refine(self.video)
        new_model = LocalHexPlane(origin_frame_idx=new_frame_idx)
        overlap_frames = self.current_model.frames[-30:]
        for f_idx in overlap_frames:
            new_model.add_frame(f_idx, self.current_model.poses[f_idx])
        self.local_models.append(new_model)
        self.current_model = new_model

    def optimize_current(self, frame_idx):
        recent_frames = self.current_model.frames[-4:]
        for f_idx in recent_frames:
            ray_o, ray_d = self.video.get_ray(f_idx)
            color_gt, depth_gt = self.video.get_ground_truth(f_idx)
            color_pred, depth_pred, weights = self.current_model.render_ray(
                ray_o, ray_d, t_n, t_f, timestep_k=f_idx
            )
            loss = self.compute_loss(color_pred, depth_pred, weights, 
                                     color_gt, depth_gt, ray_o, ray_d)
            loss.backward()

    def compute_loss(self, color_pred, depth_pred, weights, 
                     color_gt, depth_gt, ray_o, ray_d):
        l_rgb = np.mean((color_pred - color_gt)**2)
        l_depth = np.mean((depth_pred - depth_gt)**2)
        l_near = compute_near_loss(weights, t_samples, depth_gt, self.epsilon)
        l_empty = compute_empty_loss(weights, t_samples, depth_gt, self.epsilon, t_n)
        return l_rgb + l_depth + l_near + l_empty

    def render_inference(self, ray_o, ray_d, timestep_k):
        active_models = get_active_models(self.local_models, ray_o, ray_d, timestep_k)
        if not active_models:
            return None
        total_color = 0
        total_weight = 0
        for model in active_models:
            color, depth, weights = model.render_ray(ray_o, ray_d, t_n, t_f, timestep_k)
            blend_weight = compute_blend_weight(model, ray_o, ray_d)
            total_color += blend_weight * color
            total_weight += blend_weight
        return total_color / total_weight
```

### Parameters
*   $t_k$: Preset threshold for the number of frames in a local model. Value not given in sources [S1].
*   $t_d$: Distance threshold between the optimized position of the camera and the center of the current local model. Value not given in sources [S1].
*   $\epsilon$: Width parameter for the Gaussian kernel in $\mathcal{L}_{\text{near}}$. Initially 1 cm, exponentially reduced to 1 mm [S1].
*   Overlap frames: 30 frames assigned to overlap between consecutive local models [S1].
*   Recent frames for optimization: Last 4 appended frames are consistently sampled [S1].

### Edge Cases and Pitfalls
*   **Textureless Surfaces:** Endoscopic environments often have textureless surfaces, making geometry optimization from photometric consistency difficult. This is mitigated by incorporating optical flow and stereo depth priors [S1].
*   **Pose Initialization:** The first frame is assigned an identity pose matrix. Subsequent frames are initialized with the previous frame's pose. This can lead to drift if not properly regularized by the geometric losses [S1].
*   **Model Switching:** The transition between local models must be smooth. The overlap of 30 frames and the refinement phase before switching are critical to prevent discontinuities in the reconstructed scene and camera trajectory [S1].
*   **Inference Aggregation:** When a ray falls within the overlap region of multiple local models, blending weights must be calculated based on proximity to the centers of the local models to ensure coherent rendering [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The representation allows for boundlessly large scenes without prohibitive memory growth by using local models with high feature grid resolution [S1].
*   **Measured Performance:** Tested on sequences up to 5000 frames, which is five times the length handled in previous methods [S1]. Achieves pose accuracy competitive with dedicated pose estimation frameworks on the StereoMIS dataset [S1].
*   **Strengths:** Handles arbitrarily long dynamic sequences; no external tracking required; joint optimization of pose and scene; robust to textureless surfaces via multi-modal supervision [S1].
*   **Limitations:** Requires rectified stereo endoscopic video; relies on external tools (RAFT) for depth and flow estimation; progressive nature may accumulate errors if not properly regularized [S1].
*   **When to Use:** Dynamic endoscopic surgery reconstruction where camera poses are unknown and sequences are long [S1].

## Background
FLex was proposed to address the challenges of 4D reconstruction in highly dynamic endoscopic scenes without prior camera pose information [S1]. It builds on HexPlane, which represents dynamic scenes using an explicit 4D feature grid paired with an implicit MLP [S1]. The method incorporates concepts from LocalRF for progressive optimization and uses optical flow and depth priors from Rematas et al. for geometric regularization [S1]. It was tested on the StereoMIS dataset [S1].

## Sources
[S1] FLex: joint pose and dynamic radiance fields optimization for stereo endoscopic videos, https://doi.org/10.1007/s11548-025-03446-6, fetched 2026-10-26
