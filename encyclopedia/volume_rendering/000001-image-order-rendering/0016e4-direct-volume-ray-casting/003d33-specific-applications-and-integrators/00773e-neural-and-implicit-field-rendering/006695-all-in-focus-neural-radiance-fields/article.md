# All-in-Focus Neural Radiance Fields

Also called: DC-NeRF, Dual-Camera All-in-Focus Neural Radiance Fields

## Overview
All-in-Focus Neural Radiance Fields (DC-NeRF) is a framework for synthesizing all-in-focus (AiF) novel views from dual-camera image pairs (main and ultra-wide) where the main camera exhibits consistent defocus blur due to fixed autofocus [S1]. It leverages the complementary characteristics of smartphone cameras: the main camera provides high-resolution details, while the ultra-wide camera provides a deeper depth-of-field (DoF) as a sharp reference [S1]. Unlike standard NeRF methods that fail under consistent defocus blur due to lack of sharp reference, DC-NeRF restores sharp details by transferring the deep DoF from the ultra-wide camera while preserving the high-quality regions of the main camera [S1]. It differs from siblings like Multi-frame Depth Estimation via Volume Rendering by explicitly modeling the dual-camera geometry and defocus fusion rather than estimating depth from single-view cues [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of dual-camera image pairs for a scene. For each view, the main camera provides focal stacks (foreground-focused and background-focused images) or a single defocused image, and the ultra-wide camera provides a sharp image [S1]. Camera poses and intrinsics for both cameras are required [S1].
*   **Outputs:** An all-in-focus novel view rendered from arbitrary viewpoints [S1].

**Data Structures:**
1.  **NeRF Models:** Two separate Multi-Layer Perceptrons (MLPs) are trained:
    *   $M_{uw}$: Ultra-wide NeRF model.
    *   $M_{main}$: Main camera NeRF model.
    *   Each MLP takes a 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input and outputs color $\mathbf{C}$ and density $\sigma$ [S1].
2.  **Fusion Module:** Two additional MLPs (or a single module with two heads) used to predict blending weights and defocus parameters [S1].
3.  **Alignment Data:**
    *   Homography matrix $H$ for image-level alignment [S1].
    *   Optical flow field $\mathbf{F}$ for pixel-level alignment [S1].
    *   Confidence map $M_c$ for ultra-wide rays [S1].
4.  **Defocus Parameters:** Learnable parameters $\theta_{defocus}$ used to predict a defocus map [S1].

**Numbered Steps:**

1.  **Spatial Alignment:**
    *   Align the ultra-wide camera image $I_{uw}$ to the main camera coordinate system using image registration (homography warping) and pixel-level optical flow warping [S1]. Let the aligned ultra-wide image be $I_{w,a}$ [S1].
    *   Compute a confidence map $M_c$ for the aligned ultra-wide image to identify regions with reliable alignment [S1].

2.  **Color Matching:**
    *   Apply histogram matching to align the color distribution of the aligned ultra-wide image $I_{w,a}$ with the main camera image $I_{main}$ [S1].

3.  **Stage 1: Train Separate NeRF Models:**
    *   Train $M_{uw}$ using rays sampled from the aligned ultra-wide image $I_{w,a}$ [S1].
    *   Train $M_{main}$ using rays sampled from the main camera image $I_{main}$ [S1].
    *   **Constraint:** For $M_{uw}$, discard rays from low-confidence regions (where $M_c$ is low) from the start of training to mitigate artifacts [S1].
    *   **Loss:** Both models are supervised by Mean Squared Error (MSE) loss:
        $$ L_{recon} = \sum_{r=1}^{N} \| \mathbf{C}(r) - \hat{\mathbf{C}}(r) \|_2^2 $$
        where $\mathbf{C}(r)$ is the rendered color, $\hat{\mathbf{C}}(r)$ is the target color, and $N$ is the number of rays [S1].

4.  **Stage 2: Defocus-Aware Fusion:**
    *   Fix the parameters of $M_{uw}$ and $M_{main}$ [S1].
    *   For a given ray $r$ passing through a pixel, determine the corresponding rays in both aligned ultra-wide and main camera views [S1].
    *   Predict a blending weight $w$ and rendered radiance using the fusion MLPs [S1].
    *   **Defocus Map Prediction:** Use learnable defocus parameters $\theta_{defocus}$ and the disparity map to predict a defocus map [S1]. This map guides the fusion of the aligned camera pair [S1].
    *   **Blending Mask:** Synthesize a blending mask to fuse the aligned images [S1]. If the defocus-aware fusion module fails or is disabled, use the disparity map as a fallback mask [S1].
    *   **Loss:** Apply fusion loss $L_{fusion}$ and focus loss $L_{focus}$ during training [S1]. Removing either degrades performance [S1].

5.  **Rendering:**
    *   For a novel view, cast rays through the scene [S1].
    *   For each ray, query both $M_{uw}$ and $M_{main}$ (or the fused representation) to obtain color and density [S1].
    *   Composite the final color using the blending weights predicted by the fusion module [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class NeRF_MLP:
    """Simple MLP taking position and direction, returning color and density."""
    def __init__(self):
        pass
    def forward(self, positions, directions):
        # Returns color and density tensors
        return np.zeros_like(positions), np.zeros(len(positions))

class Fusion_MLP:
    """MLP predicting blending weight and fused color from dual inputs."""
    def __init__(self):
        self.defocus_params = np.zeros(1)
    def forward(self, color_main, color_uw, disparity):
        weight = np.ones_like(disparity)
        fused_color = (color_main + color_uw) / 2.0
        return weight, fused_color

def compute_homography(src, dst):
    return np.eye(3)

def compute_optical_flow(src, dst):
    return np.zeros((src.shape[0], src.shape[1], 2))

def warp_image(img, H, flow):
    return img

def histogram_match(img, ref):
    return img

def compute_confidence_map(aligned, ref):
    return np.ones_like(aligned[..., 0])

def sample_rays(poses, intrinsics, height, width):
    origins = np.zeros((height, width, 3))
    directions = np.zeros((height, width, 3))
    return origins, directions

def train_dc_nerf(main_images, uw_images, poses_main, poses_uw, intrinsics_main, intrinsics_uw, height, width):
    model_uw = NeRF_MLP()
    model_main = NeRF_MLP()
    fusion_module = Fusion_MLP()

    lr = 0.0001
    epochs = 1000
    threshold = 0.5

    aligned_uw_images = []
    confidence_maps = []
    for uw_img, main_img in zip(uw_images, main_images):
        H = compute_homography(uw_img, main_img)
        flow = compute_optical_flow(uw_img, main_img)
        aligned_img = warp_image(uw_img, H, flow)
        aligned_img = histogram_match(aligned_img, main_img)
        conf_map = compute_confidence_map(aligned_img, main_img)
        aligned_uw_images.append(aligned_img)
        confidence_maps.append(conf_map)

    for epoch in range(epochs):
        for main_img, aligned_uw_img, conf_map in zip(main_images, aligned_uw_images, confidence_maps):
            rays_o_main, rays_d_main = sample_rays(poses_main, intrinsics_main, height, width)
            targets_main = main_img

            rays_o_uw, rays_d_uw = sample_rays(poses_uw, intrinsics_uw, height, width)
            targets_uw = aligned_uw_img

            valid_uw_mask = conf_map > threshold
            valid_uw_o = rays_o_uw[valid_uw_mask]
            valid_uw_d = rays_d_uw[valid_uw_mask]
            valid_uw_t = targets_uw[valid_uw_mask]

            c_main, _ = model_main.forward(rays_o_main, rays_d_main)
            loss_main = np.mean((c_main - targets_main) ** 2)

            c_uw, _ = model_uw.forward(valid_uw_o, valid_uw_d)
            loss_uw = np.mean((c_uw - valid_uw_t) ** 2)

            # Perform gradient descent update [G]

    for epoch in range(epochs):
        for main_img, aligned_uw_img in zip(main_images, aligned_uw_images):
            rays_o, rays_d = sample_rays(poses_main, intrinsics_main, height, width)
            targets = main_img

            c_main, _ = model_main.forward(rays_o, rays_d)
            c_uw, _ = model_uw.forward(rays_o, rays_d)

            disparity = np.zeros((height, width))
            weight, fused_color = fusion_module.forward(c_main, c_uw, disparity)

            loss_fusion = np.mean((fused_color - targets) ** 2)
            loss_focus = np.mean((fused_color - targets) ** 2)

            # Perform gradient descent update [G]

    return model_uw, model_main, fusion_module

def render_novel_view(model_uw, model_main, fusion_module, novel_pose, intrinsics, height, width):
    rays_o, rays_d = sample_rays([novel_pose], intrinsics, height, width)
    rays_o = rays_o[0]
    rays_d = rays_d[0]

    c_main, _ = model_main.forward(rays_o, rays_d)
    c_uw, _ = model_uw.forward(rays_o, rays_d)

    disparity = np.zeros((height, width))
    weight, fused_color = fusion_module.forward(c_main, c_uw, disparity)

    return fused_color.reshape(height, width, 3)
```

**Parameters:**
*   **Learnable defocus parameters:** Used in the defocus-aware fusion module to predict the defocus map [S1].
*   **Loss weights:** $L_{fusion}$ and $L_{focus}$ are applied during training [S1].
*   **Threshold:** For confidence map filtering (Not given in the sources).

**Edge Cases and Pitfalls:**
*   **Severe Defocus Blur:** Optical flow networks suffer from artifacts when processing severely defocused main-camera images, causing misalignment at object edges [S1].
*   **Large Displacement:** Large displacement between the two cameras in a dual-camera system can lead to poor alignment [S1].
*   **Fusion Region Selection:** Fusion region selection between the two cameras is a known challenge [S1].
*   **Unaligned Inputs:** Directly using unaligned ultra-wide inputs with a single NeRF and predicted defocus parameters fails to restore blurred regions, as consistent blur across main-camera views provides no supervision for ray correspondence [S1].
*   **Low-Quality Ultra-Wide Details:** The radiance field trained on ultra-wide camera rays may fail to render fine details due to lower imaging quality, preventing the restoration of corresponding main camera regions [S1].

## Subtopics

### Refocusing
DC-NeRF supports refocusing by shifting the focal plane to a different depth and adjusting blur intensity using the disparity map and defocus parameters [S1].

### Split Diopter
The method supports split diopter effects, keeping foreground and background in focus while blurring the middle region without continuous DoF [S1].

## Operating characteristics
*   **Time Complexity:** Training and inference times are higher than other NeRF methods due to the dual-MLP fusion architecture [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On an Nvidia 3090 GPU, DC-NeRF requires 25 hours for training and 30 seconds for inference per view, compared to 18-22 hours and 14-16 seconds for baselines like Deblur-NeRF and DoF-NeRF [S1].
*   **Strengths:** Handles consistent defocus blur by using the ultra-wide camera as a sharp reference; preserves high-quality regions of the main camera; jointly optimizes all input views to enforce multi-view consistency; does not require pre-training on external datasets [S1].
*   **Limitations:** Higher computational cost; sensitive to misalignment at edges due to defocus blur; limited by the imaging quality of the ultra-wide camera [S1].
*   **When to Use:** When synthesizing novel views from smartphone dual-camera inputs with consistent defocus blur and no manual refocusing [S1].
*   **When Not to Use:** When single-camera inputs are available and defocus is inconsistent (other NeRF methods may suffice); when computational resources are extremely limited [S1].

## Background
DC-NeRF was introduced by Xianrui Luo, Zijin Wu, Juewen Peng, Huiqiang Sun, Zhiguo Cao, and Guosheng Lin in 2025 [S1]. It is the first framework capable of synthesizing all-in-focus neural radiance fields from inputs without manual refocusing, addressing the failure of current NeRF methods when the camera is focused on a fixed object for all views [S1]. The method builds on the foundational mechanism of Direct Volume Ray Casting [19-direct-volume-ray-casting.md], including ray definition, sampling, interpolation, and transfer function mapping [S1]. However, it diverges in the Compositing (Integration) step [S1] by introducing a defocus-aware fusion module [S1]. It is used in the DC-NeRF framework for novel view synthesis from smartphone dual-camera inputs [S1].

## Sources
[S1] Dual-Camera All-in-Focus Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3537178, fetched 2026-10-30
