# RePaint-NeRF

Also called: Iterative DU, Iterative Dataset Update

## Overview
RePaint-NeRF is a framework for editing 3D content in Neural Radiance Fields (NeRF) using text prompts by leveraging a pre-trained diffusion model to guide changes in designated 3D content, ensuring view consistency and scene integrity [S1]. It solves the problem of inconsistent edits across viewpoints by iteratively updating the training dataset images with a diffusion model and retraining the NeRF on these updated images [S2]. Unlike methods that apply diffusion guidance directly to NeRF gradients (e.g., SDS), RePaint-NeRF (specifically its variant Instruct-NeRF2NeRF) operates by alternating between editing the "dataset" of NeRF input images and updating the underlying 3D representation [S2]. This iterative process allows for gradual percolation of diffusion priors into the 3D scene, preventing the drift and inconsistency associated with one-time dataset updates or per-frame edits [S2].

## How it works
RePaint-NeRF consists of two distinct stages: Semantic Mask Extraction and Text-to-3D Content Editing [S1]. The method takes a pre-captured NeRF scene, its source data (images, camera poses, calibration), and a natural-language instruction as input, and produces an edited NeRF and edited input images [S2].

### Inputs and Outputs
*   **Inputs:**
    *   Pre-trained NeRF model $g_\theta$ (typically Instant-NGP [S1] or Nerfacto [S2]).
    *   Training dataset images $I^0_v$ and camera poses/calibration (from COLMAP) [S1, S2].
    *   Text instruction $c_T$ (e.g., "turn him into Albert Einstein") [S2].
    *   Optional: Background prompt $c_{BGT}$ (e.g., "leaves") to fill black holes [S1].
*   **Outputs:**
    *   Edited NeRF model parameters $\theta$ [S1, S2].
    *   Edited dataset images $I^{final}_v$ [S2].

### Data Structures
*   **NeRF Model:** Instant-NGP multi-resolution hash grid structure [S1] or Nerfacto [S2].
*   **Feature Map:** Size $H \times W \times 512$, interpolated from CLIP-distilled features [S1].
*   **Depth Map:** Size $H \times W \times 1$, normalized to range $[0, 1]$ [S1].
*   **Mask:** Binary mask $I_{mask}^{H \times W \times 1}$ [S1].
*   **Dataset:** List of images $I_v$ indexed by viewpoint $v$ [S2].

### Stage 1: Semantic Mask Extraction
The goal is to extract a view-consistent semantic mask for the target object [S1].

1.  **Feature and Depth Supervision:**
    *   Extract feature maps from a pre-trained CLIP model via feature distillation (DFF) [S1]. All feature maps are interpolated to size $H \times W \times 512$ [S1].
    *   Predict rough depth maps using a monocular depth estimation model (MiDAS) [S1]. Depth maps are normalized to $[0, 1]$ [S1].
2.  **Optimization:**
    *   Optimize the NeRF parameters $\theta$ and a semantic feature network $s: \mathbf{x} \to \mathbf{f}$ to minimize the first-stage loss:
        $$
        L_{first-stage} = L_{color} + \lambda_{feature} L_{feature} + \lambda_{depth} L_{depth}
        $$
    *   $L_{color}$ is the standard photometric loss [S1].
    *   $L_{feature}$ encourages the rendered feature map $F_I$ to match the distilled features [S1].
    *   $L_{depth}$ supervises the rendered depth $\hat{D}(r)$ against the predicted depth $D(r)$:
        $$
        L_{depth} = \sum_{r \in R} (D(r) - \hat{D}(r))^2
        $$
        where $D(r)$ is the depth predicted by MiDAS [S1].
3.  **Mask Generation:**
    *   Render the feature map $F_I$ from the optimized NeRF [S1].
    *   Compute the mask using a selected patch feature $F_{patch}$ (mean feature of the target object):
        $$
        I_{mask}^{H \times W \times 1} = 1(Sim(F_{patch}, F_I) > \alpha)
        $$
        where $Sim$ is a similarity function and $\alpha$ is a threshold [S1]. Patch features are preferred over text features for more accurate segmentation [S1].
4.  **Parameters:**
    *   Optimizer: Adam [S1].
    *   Learning rate: $1e-2$ [S1].
    *   Batch size: 4096 [S1].
    *   Steps: 2000 [S1].

### Stage 2: Text-to-3D Content Editing
The goal is to modify the masked area according to the text prompt while preserving the unmasked area [S1].

1.  **Base NeRF Training:**
    *   Train a base NeRF using the original images and the generated mask [S1, S2].
    *   Optimizer: Adan [S1].
    *   Learning rate: $1e-3$ decaying to $1e-4$ [S1].
    *   Batch size: 1 [S1].
    *   Steps: 3000 [S1].
2.  **Iterative Update Loop:**
    *   The loop alternates between Image Updates and NeRF Updates [S2].
    *   **Image Update (Editing):**
        *   For a viewpoint $v$, render the current NeRF to get $I^i_v$ [S2].
        *   Create a noisy input $z_t$ by adding noise to $I^i_v$. The noise level $t$ is chosen randomly from $[t_{min}, t_{max}]$ [S2].
        *   Edit the image using InstructPix2Pix $U_\theta$:
            $$
            I^{i+1}_v \leftarrow U_\theta(I^i_v, t; I^0_v, c_T)
            $$
            Inputs: conditioning image $c_I = I^0_v$ (original unedited image), text instruction $c_T$, and noisy input $z_t$ [S2].
        *   Replace the dataset image: $Dataset[v] = I^{i+1}_v$ [S2].
        *   Denoising steps: Fixed number of steps $s$ (typically 20) using DDIM sampling [S2].
    *   **NeRF Update:**
        *   Sample random rays from the entire updated dataset [S2].
        *   Compute loss and update NeRF parameters [S2].
        *   Loss functions: L1 and LPIPS [S2].
        *   Number of NeRF updates $n$ per iteration: typically 10 [S2].
        *   Number of image updates $d$ per iteration: typically 1 [S2].
3.  **Loss Functions for Editing:**
    *   The total loss for the editing phase is:
        $$
        L_{repaint} = \lambda_{unmask} L_{unmask} + \lambda_{clip} L_{clip}
        $$
    *   **Unmasked Color Loss:** Preserves the unmasked region:
        $$
        L_{unmask} = \sum_{r \in R} (C(r)_{unmask} - \hat{C}(r)_{unmask})^2
        $$
        where $C(r)_{unmask} = C(r) \times 1(I_{mask} < 0.5)$ and $\hat{C}(r)_{unmask} = \hat{C}(r) \times 1(I_{mask} < 0.5)$ [S1].
    *   **CLIP Loss:** Guides the filling of "black holes" (exposed unseen areas) using a background prompt $c_{BGT}$:
        $$
        L_{clip} = -Sim(Z_I, Z_{BGT})
        $$
        where $Z_I$ is the latent feature of the rendered image $I$ and $Z_{BGT}$ is the latent feature of the background prompt encoded by CLIP [S1].
4.  **Parameters:**
    *   Noise range $[t_{min}, t_{max}]$: $[0.02, 0.98]$ [S2].
    *   Classifier-free guidance weights: $s_I = 1.5$ (image), $s_T = 7.5$ (text) [S2].
    *   $\lambda_{unmask}$: Typically 100 [S1].
    *   Max iterations: 30,000 [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def l1_loss(a, b):
    return sum(abs(a[i] - b[i]) for i in range(len(a))) / len(a)

def l2_loss(a, b):
    return sum((a[i] - b[i])**2 for i in range(len(a))) / len(a)

def add_noise(img, t):
    noise = [random.gauss(0, 1) for _ in img]
    return [t * noise[i] + (1 - t) * img[i] for i in range(len(img))]

def ddim_sample(noisy_img, conditioning_img, text_prompt, steps=20):
    current = noisy_img
    for _ in range(steps):
        current = conditioning_img
    return current

def interpolate(features, target_size):
    return features

def normalize(depth_map):
    min_d, max_d = min(depth_map), max(depth_map)
    return [(d - min_d) / (max_d - min_d) for d in depth_map]

def similarity(f1, f2):
    dot = sum(f1[i] * f2[i] for i in range(len(f1)))
    norm1 = math.sqrt(sum(x**2 for x in f1))
    norm2 = math.sqrt(sum(x**2 for x in f2))
    return dot / (norm1 * norm2) if norm1 * norm2 > 0 else 0.0

def random_order(viewpoints):
    order = list(viewpoints)
    random.shuffle(order)
    return order

def adam_step(params, grads, lr):
    for p, g in zip(params, grads):
        p -= lr * g

def sample_rays(poses, batch_size):
    return [random.choice(poses) for _ in range(batch_size)]

def get_gt_color(rays, images):
    return [images[ray.v] for ray in rays]

def get_gt_depth(rays, depths):
    return [depths[ray.v] for ray in rays]

def get_gt_feature(rays, features):
    return [features[ray.v] for ray in rays]

def repaint_nerf_stage1(nerf_model, images, poses, clip_model, midas_model, lr=1e-2, batch_size=4096, steps=2000):
    optimizer_params = nerf_model.parameters()
    features = [clip_model(img) for img in images]
    features = [interpolate(f, (H, W, 512)) for f in features]
    depths = [midas_model(img) for img in images]
    depths = [normalize(d) for d in depths]
    
    for step in range(steps):
        rays = sample_rays(poses, batch_size)
        color, depth, feature = nerf_model.ray_march(rays)
        gt_color = get_gt_color(rays, images)
        gt_depth = get_gt_depth(rays, depths)
        gt_feature = get_gt_feature(rays, features)
        l_color = l1_loss(color, gt_color)
        l_depth = l2_loss(depth, gt_depth)
        l_feature = l2_loss(feature, gt_feature)
        loss = l_color + l_feature + l_depth
        grads = compute_gradients(loss, optimizer_params)
        adam_step(optimizer_params, grads, lr)
        
    F_I = nerf_model.render_feature_map(images, poses)
    mask = [1.0 if similarity(F_patch, F_I[i]) > alpha else 0.0 for i in range(len(F_I))]
    return mask

def repaint_nerf_stage2(nerf_model, images, poses, mask, text_prompt, bg_prompt, 
                        lr=1e-3, max_iter=30000, d=1, n=10, t_min=0.02, t_max=0.98):
    optimizer_params = nerf_model.parameters()
    I_0 = images.copy()
    
    for iteration in range(max_iter):
        viewpoints = random_order(poses)
        for _ in range(d):
            v = viewpoints.pop(0)
            I_i_v = nerf_model.render(v)
            t = random.uniform(t_min, t_max)
            z_t = add_noise(I_i_v, t)
            I_i1_v = ddim_sample(z_t, I_0[v], text_prompt)
            images[v] = I_i1_v
            
        for _ in range(n):
            rays = sample_rays(poses, images)
            C_r, C_hat_r = nerf_model.ray_march(rays)
            C_unmask = [C_r[i] * (1.0 if mask < 0.5 else 0.0) for i in range(len(C_r))]
            C_hat_unmask = [C_hat_r[i] * (1.0 if mask < 0.5 else 0.0) for i in range(len(C_hat_r))]
            l_unmask = l2_loss(C_unmask, C_hat_unmask)
            I_rendered = nerf_model.render_all_viewpoints(images, poses)
            Z_I = clip_encoder(I_rendered)
            Z_BGT = clip_encoder(bg_prompt)
            l_clip = -similarity(Z_I, Z_BGT)
            loss = 100 * l_unmask + 1.0 * l_clip
            grads = compute_gradients(loss, optimizer_params)
            adam_step(optimizer_params, grads, lr)
    return nerf_model, images
```

### Edge Cases and Pitfalls
*   **Black Holes:** If the newly generated object is smaller than the original, previously covered areas become "black holes" because the content is unknown to the model [S1]. Mitigated by adding a background prompt and CLIP loss [S1].
*   **Inconsistency:** At early iterations, edited images may perform inconsistent edits across viewpoints. This is handled by the iterative process where images are progressively re-rendered and updated, allowing them to converge on a globally consistent depiction [S2].
*   **Drift:** Recurrent synthesis can cause drift. This is prevented because the diffusion model is conditioned on the un-edited images ($I^0_v$), keeping it grounded [S2].
*   **Mask Noise:** Noise in depth estimation causes imprecise semantic mask segmentation. Mitigated by adding coarse depth supervision from MiDAS [S1].
*   **Unmasked Constraint:** When $\lambda_{unmask} = 0$, no constraints are applied to the background, allowing the diffusion model to alter it completely [S1]. Gradually increasing $\lambda_{unmask}$ enforces shape/appearance preservation [S1]. If $\lambda_{unmask}$ is too large, it severely restricts the diffusion model's generative ability and slows generation speed [S1].

## Subtopics

### Unmasked Region Weighting
A scalar weight $\lambda_{unmask}$ applied to the loss function that constrains the unmasked region to prevent unwanted diffusion model changes [S1]. When $\lambda_{unmask} = 0$, no constraints are applied to the background, allowing the diffusion model to alter it completely. Gradually increasing $\lambda_{unmask}$ enforces shape/appearance preservation. Typical value is 100; too large values restrict the diffusion model's generative ability and slow generation speed [S1].

### Mask+SDS
A variant that uses Score Distillation Sampling (SDS) instead of CLIP loss for guidance. It produces significantly better texture and shape than Mask+CLIP because SDS provides stronger gradient guidance for the diffusion model [S1].

### View-consistent Editing (VcEDIT)
A method enhancing editing consistency using cross-attention and editing consistency modules [S3]. It uses a cross-attention consistency module (CCM) to harmonize cross-attention maps across all views for coherent edits [S3]. It uses an editing consistency module (ECM) to calibrate inconsistent editing outputs by fine-tuning a source-cloned 3DGS and rendering it back to images [S3]. It introduces an iterative pattern of editing rendered images and updating the 3DGS for refinement, integrating 3DGS for fast rendering and InfEdit for rapid processing [S3].

## Operating characteristics
*   **Time Complexity:** The method is time-consuming. A single edit can take from 5 minutes (simple color change) to over 40 minutes (complex shape change) on a single NVIDIA RTX 3090 GPU [S1]. Instruct-NeRF2NeRF takes roughly an hour on a single NVIDIA Titan RTX (15GB memory) for 30k iterations [S2].
*   **Memory Complexity:** High memory usage due to rendering full views and storing multiple image representations. Instant-NGP is used to accelerate training and reduce memory footprint [S1].
*   **Performance:** Effective for editing appearance, shape, and content in both real-world (LLFF) and synthetic (Blender) datasets [S1]. Ensures view consistency and scene integrity [S1].
*   **Strengths:** Handles complex scenes, allows for diverse edits (appearance, shape), and maintains 3D consistency through iterative refinement [S1, S2].
*   **Limitations:** Time-consuming and space-consuming [S1]. Limited by restricted view angles (e.g., editing objects composed of previous objects may fail) [S1].

## Background
RePaint-NeRF was proposed in 2023 by the authors of the IJCAI-23 paper "RePaint-NeRF: NeRF Editing via Semantic Masks and Diffusion Models" [S1]. It builds on DreamFusion [S1] for the second stage and uses feature distillation from CLIP [S1]. The iterative dataset update strategy is also central to Instruct-NeRF2NeRF [S2], which uses InstructPix2Pix for editing. The method leverages pre-trained diffusion models (Stable Diffusion [S1], InstructPix2Pix [S2]) and semantic models (CLIP [S1], LSeg [S1], MiDAS [S1]) to guide 3D editing.

## Sources
[S1] RePaint-NeRF: NeRF Editting via Semantic Masks and Diffusion Models, https://doi.org/10.24963/ijcai.2023/201, fetched 2026-10-26
[S2] Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions, https://instruct-nerf2nerf.github.io/, fetched 2026-10-28
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
