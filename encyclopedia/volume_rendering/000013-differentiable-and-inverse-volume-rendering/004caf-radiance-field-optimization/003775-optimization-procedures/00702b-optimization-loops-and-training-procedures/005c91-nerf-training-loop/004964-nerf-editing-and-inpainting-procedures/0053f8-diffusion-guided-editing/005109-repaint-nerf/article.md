# RePaint-NeRF

Also called: Iterative DU, Iterative Dataset Update

## Overview
RePaint-NeRF is a framework for editing 3D content in Neural Radiance Fields (NeRF) using text prompts by leveraging a pre-trained diffusion model to guide changes in designated 3D content, ensuring view consistency and scene integrity [S1]. It solves the problem of inconsistent edits across viewpoints by iteratively alternating between updating the training dataset images via an image-conditioned diffusion model and retraining the NeRF on these updated images [S2]. Unlike [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) which uses a single alternating loop for global edits, RePaint-NeRF explicitly separates the process into a semantic mask extraction stage and a text-guided editing stage, using CLIP-based losses to handle "black holes" (unseen regions exposed by smaller target objects) [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained NeRF scene (color and density fields), a set of captured training images $I^0_v$ with corresponding camera poses and calibration (typically from COLMAP), and a natural-language text instruction $c_T$ [S1, S2].
*   **Outputs:** An edited NeRF model and a set of edited training images [S2].

**Data Structures:**
*   **NeRF Model:** Uses Instant-NGP [Müller et al., 2022] with a multi-resolution hash grid structure [S1].
*   **Feature Map:** A view-independent semantic feature field $s: x \rightarrow f$ is optimized alongside color and density [S1]. Feature maps are interpolated to size $H \times W \times 512$ [S1].
*   **Depth Map:** Supervised depth information is normalized to range $[0, 1]$ with size $H \times W \times 1$ [S1].
*   **Mask:** A binary mask $I_{mask}^{H \times W \times 1}$ indicating the target region [S1].

**Stage 1: Semantic Mask Extraction**
The goal is to extract a view-consistent semantic mask for the target object [S1].
1.  **Feature Distillation:** A feature network $s$ is optimized to extract semantic features from 3D points [S1]. The loss function is:
    $$ L_{first-stage} = L_{color} + \lambda_{feature} L_{feature} + \lambda_{depth} L_{depth} $$
    where $L_{feature}$ encourages consistency with features from a pre-trained CLIP-based model (LSeg) [S1], and $L_{depth}$ uses supervised depth from MiDAS [Ranftl et al., 2022] to mitigate noise in depth estimation [S1].
2.  **Optimization:** In Stage 1, use Adam optimizer with learning rate $1e-2$ and batch size 4096 for 2000 steps [S1].
3.  **Mask Generation:** Render the feature map $F_I$ [S1]. Compute the mask:
    $$ I_{mask}^{H \times W \times 1} = 1(Sim(F_{patch}, F_I) > \alpha) $$
    where $F_{patch}$ is the mean feature of a selected patch, $Sim$ is a similarity function, and $\alpha$ is a threshold [S1]. Patch features are preferred over text features for higher segmentation accuracy [S1].

**Stage 2: Text-to-3D Content Editing**
The goal is to modify the masked area according to $c_T$ while preserving the unmasked background [S1].
1.  **Base NeRF Training:** Train the NeRF on the original dataset for 3000 steps using Adan optimizer (LR $1e-3$ decaying to $1e-4$, batch size 1) [S1].
2.  **Iterative Update Loop:** Perform 10,000 steps of editing [S1]. At each iteration:
    *   **Image Updates:** For each viewpoint $v$ in a random order:
        *   Render current NeRF to get $I^i_v$ [S2].
        *   Create noisy input $z_t$ by adding noise at level $t \in [t_{min}, t_{max}]$ to $I^i_v$ (SDEdit approach) [S2].
        *   Edit using InstructPix2Pix: $I^{i+1}_v \leftarrow U_\theta(I^i_v, t; I^0_v, c_T)$ [S2]. The model is conditioned on the original unedited image $I^0_v$ and text $c_T$ [S2].
        *   Update the dataset: $Dataset[v] = I^{i+1}_v$ [S2].
    *   **NeRF Updates:** Train the NeRF on random rays sampled from the entire updated dataset [S2]. The loss is:
        $$ L_{repaint} = \lambda_{unmask} L_{unmask} + \lambda_{clip} L_{clip} $$
        where:
        $$ L_{unmask} = \sum_{r \in R} (C(r)_{unmask} - \hat{C}(r)_{unmask})^2 $$
        $$ C(r)_{unmask} = C(r) \times 1(I_{mask} < 0.5) $$
        $$ \hat{C}(r)_{unmask} = \hat{C}(r) \times 1(I_{mask} < 0.5) $$
        $$ L_{clip} = -Sim(Z_I, Z_{BGT}) $$
        where $Z_I$ is the latent feature of the rendered image and $Z_{BGT}$ is the latent feature of a background prompt (BGT) encoded by CLIP [S1].
3.  **Optimization:** Use Adan optimizer with learning rate $1e-3$ decaying to $1e-4$ and batch size 1 for 10,000 steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Stage 1: Semantic Mask Extraction
# Optimize feature field s and NeRF parameters to minimize L_first_stage
# Render feature map F_I
# Compute mask I_mask = 1(Sim(F_patch, F_I) > alpha)

# Stage 2: Text-to-3D Content Editing
# Pre-train NeRF for 3000 steps
for iteration in range(10000):
    # Image Updates
    for viewpoint v in random_order(viewpoints):
        # Render current NeRF
        I_render = RenderNeRF(v)
        # Add noise at level t (SDEdit)
        t = random.uniform(t_min, t_max)
        z_t = AddNoise(I_render, t)
        # Edit with diffusion model conditioned on original image and text
        I_edited = DiffusionEdit(z_t, conditioning=I_original_v, text=c_T)
        # Update dataset
        Dataset[v] = I_edited

    # NeRF Updates
    for step in range(n):
        # Sample rays from entire dataset
        rays = SampleRays(Dataset)
        # Compute loss
        Loss = w_unmask * ComputeL_unmask(rays, I_mask) + w_clip * ComputeL_clip(rays, BGT)
        # Update NeRF
        NeRF.update(Loss)
```

## Subtopics

### Unmasked Region Weighting
A scalar weight $\lambda_{unmask}$ applied to the loss function to constrain the unmasked region [S1]. When $\lambda_{unmask} = 0$, the background is unconstrained [S1]. A typical value is 100; too large a value restricts the diffusion model's generative ability and slows generation [S1].

### Mask+SDS
A variant using Score Distillation Sampling (SDS) instead of CLIP loss for the masked region [S1]. It produces significantly better texture and shape than Mask+CLIP because SDS provides stronger gradient guidance [S1].

### View-consistent Editing (VcEDIT)
A method enhancing editing consistency using cross-attention and editing consistency modules [S3]. It uses a cross-attention consistency module (CCM) to harmonize cross-attention maps across views and an editing consistency module (ECM) to calibrate inconsistent outputs by fine-tuning a source-cloned 3D Gaussian Splatting (3DGS) model [S3]. It integrates an iterative pattern of editing rendered images and updating the 3DGS [S3].

## Operating characteristics
*   **Time Complexity:** The method is time-consuming [S1]. Editing a simple color change may take 5 minutes, while complex shape changes (e.g., car to chocolate candy) can take over 40 minutes per scene [S1].
*   **Memory Complexity:** High memory usage due to rendering full views and storing feature maps [S1]. Uses Instant-NGP to accelerate training [S1].
*   **Hardware:** Tested on a single NVIDIA RTX 3090 GPU [S1].
*   **Scaling:** Works on datasets like LLFF (resized to 504x378) and Blender (resized to 400x400) [S1].
*   **Strengths:** Ensures view consistency through iterative retraining; handles complex semantic edits; mitigates black holes with background prompts and CLIP loss [S1].
*   **Limitations:** Time-consuming; sensitive to depth estimation noise (mitigated by MiDAS supervision); limited by view angle coverage [S1].

## Background
RePaint-NeRF was proposed in 2023 by researchers presenting at IJCAI-23 [S1]. It builds on DreamFusion [Poole et al., 2022] for text-to-3D generation and DFF [Kobayashi et al., 2022] for semantic feature distillation [S1]. It addresses the limitation of previous methods that could not edit invisible content or maintain consistency in complex scenes [S1].

## Sources
[S1] RePaint-NeRF: NeRF Editting via Semantic Masks and Diffusion Models, https://doi.org/10.24963/ijcai.2023/201, fetched 2026-10-26
[S2] Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions, https://instruct-nerf2nerf.github.io/, fetched 2026-10-28
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
