# Align Your Gaussians (AYG)
## Overview
Align Your Gaussians (AYG) is a text-to-4D synthesis method that generates dynamic 3D Gaussian Splatting (3DGS) scenes from text prompts [S1][S2, unofficial]. It solves the problem of creating temporally consistent, deformable 3D content by endowing static 3DGS with dynamics via a deformation network [S2, unofficial]. It is distinguished from static 3D generation methods by its explicit modeling of motion through a text-to-video diffusion prior, and from other 4D methods like DreamGaussian4D by its use of a text-to-video model for motion capture rather than learning motion from a driving video [S1].

## How it works
**Inputs and Outputs:**
- Input: A text prompt describing the scene and its motion [S1][S2, unofficial].
- Output: A set of 3D Gaussians with static attributes (position, scale, rotation, color, opacity) [G] and a deformation field network that maps time to Gaussian attribute updates [S1][S2, unofficial].

**Data Structures:**
- **Static 3DGS:** Standard 3D Gaussian representation [G]. Positions $\mathbf{p}$, scales $\mathbf{s}$, rotations $\mathbf{q}$, colors $\mathbf{c}$, opacities $\alpha$ [G]. These are fixed after the first stage [S2, unofficial].
- **Deformation Field Network:** A neural network (architecture not specified in sources) that takes Gaussian indices and time $t$ as input, outputting displacement vectors or velocity fields to modulate the static Gaussians [S2, unofficial].

**Steps:**
The method operates in two distinct stages [S2, unofficial]:
1. **Static 3DGS Generation:**
   - Initialize a static 3DGS representation [G].
   - Optimize the static Gaussian attributes using Score Distillation Sampling (SDS) losses derived from a text-to-image diffusion model (Stable Diffusion) and a multi-view consistent prior (MVDream) [S2, unofficial].
2. **Dynamic Generation (Deformation Optimization):**
   - Freeze the static Gaussian attributes from Stage 1 [S2, unofficial].
   - Optimize only the parameters of the deformation field network [S2, unofficial].
   - The optimization uses a **Video SDS Loss** based on a text-to-video diffusion model to enforce temporal consistency and motion dynamics [S2, unofficial].
   - To prevent temporal flickering and ensure high visual quality, **Image-based SDS** losses are applied to randomly selected frames during the dynamic optimization [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# [G] compute_sds_loss, compute_mvdream_loss, compute_video_sds_loss, compute_image_sds_loss 
# are standard SDS implementations not detailed in sources.

# Stage 1: Static Initialization
gaussians = initialize_3dgs()  # [G] Standard 3DGS initialization
for step in range(static_steps):  # [G] Optimization iterations
    # [G] Standard Score Distillation Sampling (SDS) loss computation
    loss = compute_sds_loss(gaussians, text_prompt, model=StableDiffusion)
    loss += compute_mvdream_loss(gaussians, text_prompt)
    gaussians = gaussians - lr * grad(loss)  # [G] Standard gradient descent step

# Stage 2: Dynamic Deformation
deformation_net = DeformationNetwork()  # [G] Neural network for deformation
freeze_gaussians = True  # Freeze static attributes [S2, unofficial]

for step in range(dynamic_steps):  # [G] Optimization iterations
    t = random.uniform(0, 1)  # [G] Uniformly sample time step
    # Apply deformation to get dynamic view
    dynamic_gaussians = apply_deformation(gaussians, deformation_net, t)
    # [G] Standard Video Score Distillation Sampling loss computation
    loss_video = compute_video_sds_loss(dynamic_gaussians, text_prompt, model=TextToVideoDiffusion)

    # Image-based SDS for quality on random frames [S2, unofficial]
    if random.random() < 0.5:
        # [G] Standard Image Score Distillation Sampling loss computation
        loss_image = compute_image_sds_loss(dynamic_gaussians, text_prompt, model=StableDiffusion)
        loss = loss_video + loss_image
    else:
        loss = loss_video

    deformation_net = deformation_net - lr * grad(loss)  # [G] Standard gradient descent step
```

**Parameters:**
- **Text Prompt:** Describes the object and motion [S1][S2, unofficial].
- **Diffusion Models:** Stable Diffusion (image), MVDream (multi-view), Text-to-Video Diffusion (motion) [S2, unofficial].
- **Loss Weights:** Not given in the sources [S2, unofficial].
- **Deformation Field Capacity:** Not given in the sources [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Temporal Inconsistency:** Without the image-based SDS on random frames, the video SDS loss alone may lead to flickering or quality degradation [S2, unofficial].
- **Deformation Field Capacity:** Not given in the sources [S2, unofficial].

## Subtopics

### [Conditional 3D Gaussian Splatting Generation](15578-conditional-3d-gaussian-splatting-generation.md)
Generates 3DGS conditioned on input images or text, focusing on static or single-view consistency, whereas AYG explicitly targets 4D dynamic synthesis.

## Operating characteristics
- **Time Complexity:** High, due to iterative optimization using multiple diffusion models (SDS) [S2, unofficial].
- **Memory Complexity:** Moderate, storing static Gaussians and the deformation network parameters [S2, unofficial].
- **Strengths:** Enables text-to-4D generation with explicit dynamic control via text prompts [S1].
- **Limitations:** Relies on heavy diffusion-based optimization (SDS), which is computationally expensive [S2, unofficial].
- **When to use:** Not given in the sources [S2, unofficial].
- **When not to use:** Not given in the sources [S2, unofficial].

## Background
AYG was introduced as a method to extend 3D Gaussian Splatting to 4D by incorporating deformation fields [S1][S2, unofficial]. It builds on the success of 3D generation using SDS [S2, unofficial]. It is cited in surveys of 3D editing and generation, highlighting its role in enabling text-to-4D synthesis and deformation [S1][S2, unofficial].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
