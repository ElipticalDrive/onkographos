# GSEdit


## Overview
GSEdit is a method that takes a texture mesh or pre-trained 3D Gaussian Splatting (3DGS) representation as input and updates it using Instruct-Pix2Pix and Score Distillation Sampling (SDS) loss [S1, unofficial]. It differs from sibling methods like [GaussianObject](17321-gaussianobject.md) and [Promptable Explicit Scene Representation](15906-promptable-explicit-scene-representation.md) by relying on 2D diffusion priors and SDS optimization rather than explicit multi-view consistency constraints or dedicated texture mapping networks [S1, unofficial].

## How it works
**Inputs:** A pre-trained 3D Gaussian Splatting representation or a texture mesh [S1, unofficial]. Text or image instructions specifying the desired edit [S1, unofficial].

**Outputs:** An edited 3D Gaussian Splatting representation or texture mesh [S1, unofficial].

**Data Structures:** The method operates on the standard 3DGS data structure: a set of $N$ Gaussians, each defined by position $\mathbf{\mu}_i$, covariance $\mathbf{\Sigma}_i$ (or rotation $\mathbf{R}_i$ and scale $\mathbf{s}_i$), opacity $\alpha_i$, and spherical harmonic coefficients for color $\mathbf{c}_i$ [G]. For mesh inputs, the structure includes vertex positions, face connectivity, and UV coordinates [S1, unofficial].

**Steps:**
1. Initialize optimization with the parameters of the input 3DGS or texture mesh [S1, unofficial].
2. Render multiple views of the current 3DGS or mesh using differentiable rasterization [G].
3. Pass each rendered view through Instruct-Pix2Pix conditioned on the edit instruction to obtain a target edited image [S1, unofficial].
4. Compute the SDS loss between the rendered view and the edited image, which yields gradients with respect to the 3DGS or mesh parameters [S1, unofficial].
5. Update the 3DGS or mesh parameters via gradient descent to minimize the SDS loss [S1, unofficial].
6. Repeat steps 2–5 for a fixed number of iterations or until convergence [S1, unofficial].

**Formulas:**
The optimization minimizes the SDS loss:
$$\mathcal{L}_{SDS} = \mathbb{E}_{t, \epsilon} \left[ w(t) \left( \epsilon_\theta(\mathbf{x}_t; y) - \epsilon \right) \frac{\partial \mathbf{x}_0}{\partial \theta} \right]$$
where $\mathbf{x}_0$ is the rendered view, $y$ is the edit instruction, $\theta$ are the 3DGS or mesh parameters, $\epsilon$ is the predicted noise from the diffusion model, and $w(t)$ is the timestep weighting function [G].

**Parameters:**
- Number of optimization iterations: Not given in the sources. [S1, unofficial]
- Learning rate: Not given in the sources. [S1, unofficial]
- Instruct-Pix2Pix model weights: Standard pretrained weights [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Geometric Inconsistency:** Direct application of SDS loss can produce inconsistent geometry across views, a known limitation that subsequent methods address by introducing depth conditioning or cross-attention maps [S1, unofficial].
- **Precision:** The optimization is sensitive to the learning rate and iteration count, requiring careful tuning [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def GSEdit(input_gaussians, edit_instruction, num_iterations, learning_rate):
    """
    Edits a 3D Gaussian Splatting or texture mesh using Instruct-Pix2Pix and SDS loss.
    
    Args:
        input_gaussians: Pre-trained 3DGS or texture mesh object.
        edit_instruction: Text or image instruction for the edit.
        num_iterations: Number of optimization steps.
        learning_rate: Step size for gradient descent.
        
    Returns:
        Edited 3DGS or texture mesh.
    """
    # Extract trainable parameters: positions, scales, rotations, opacities, SH coefficients [G]
    params = extract_parameters(input_gaussians)
    for step in range(num_iterations):
        # Render multiple views using differentiable rasterization [G]
        rendered_views = []
        for camera in get_camera_poses():
            rendered_views.append(render_gaussians(params, camera))
        
        edited_views = []
        for view in rendered_views:
            # Condition Instruct-Pix2Pix on the rendered view and instruction [S1, unofficial]
            target = apply_instruct_pix2pix(view, edit_instruction)
            edited_views.append(target)
        
        # Compute SDS loss gradients [G]
        loss = compute_sds_loss(rendered_views, edited_views)
        
        # Update parameters via gradient descent [G]
        params = params - learning_rate * compute_gradients(loss, params)
        
    return reconstruct_gaussians(params)

def render_gaussians(params, camera):
    # Project 3D Gaussians to 2D, sort by depth, and alpha-composite per pixel [G]
    projected = project_to_screen(params, camera)
    sorted_indices = sort_by_depth(projected)
    return alpha_composite(projected, sorted_indices)

def apply_instruct_pix2pix(image, prompt):
    # Standard image-to-image diffusion model conditioned on text prompt [G]
    return stable_diffusion_i2i(image, prompt)

def compute_sds_loss(rendered, targets):
    # Standard SDS formulation: gradient of diffusion prediction w.r.t. input image [G]
    total_grad = 0.0
    for r, t in zip(rendered, targets):
        noise = random_normal_like(r)
        noisy_r = r + noise
        pred_noise = diffusion_model(noisy_r, prompt=t.prompt)
        grad = gradient_of((pred_noise - noise).pow(2).mean(), r)
        total_grad -= grad
    return total_grad
```

## Subtopics

### Albedo Editing via Proxy Plane Spawning
A variant that focuses on editing the albedo of 3DGS by initializing new Gaussians on a textured proxy plane [S2]. It places these Gaussians in 3D space using proxy depth and spawns additional albedo Gaussians by randomly sampling 20% of the pixels covered by the edit in the edited view [S2]. The augmented set of albedo Gaussians is then re-optimized to match the edited albedo images rendered from multiple viewpoints [S2]. This method is chosen when fine-grained albedo editing is required without altering geometry [S2].

### GaussianPrediction
A variant for dynamic scene modeling and future scenario synthesis [S3, unofficial]. It encodes position at a certain frequency and feeds it with a time coefficient into an MLP to predict the deformation of Gaussians [S3, unofficial]. It uses another MLP to derive the lifespan of a Gaussian indirectly to improve rendering quality [S3, unofficial]. It initializes key points using clustering techniques to drive Gaussians with motion similarity and spatial proximity, adding key points by localizing places with greater Gaussian gradient norm [S3, unofficial]. It learns the weight each key point contributes to Gaussians for deformation, a time-independent process, and uses a Graph Convolution Network to extract relational features between key points across frames, passing through a single-layer MLP to predict future motion and calculate predicted Gaussians [S3, unofficial]. This method is chosen for dynamic scene prediction and reconstruction [S3, unofficial].

### Video-3DGS
A variant for video reconstruction and editing [S3, unofficial]. It leverages an off-the-shelf open-vocabulary video object segmentation network to conduct Spatial Decomposition, extracting foreground moving objects (Frg-3DGS) and background points (Bkg-3DGS) [S3, unofficial]. It conducts Temporal Decomposition to divide the video sequence into several clips to minimize foreground motion for COLMAP process management [S3, unofficial]. It introduces MC-COLMAP to estimate point clouds from videos, recursively invoking COLMAP on certain clips in order of increasing frames until success [S3, unofficial]. Bkg-3DGS and Frg-3DGS are initialized and deformed by distinct deformation networks, and the frame is rendered by the learnable combination of these two kinds of Gaussians [S3, unofficial]. This method is chosen for dynamic video scene reconstruction [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to use:** Not given in the sources. [S1, unofficial]
- **When not to use:** Not given in the sources. [S1, unofficial]

## Background
GSEdit was introduced as part of the recent advances in 3D Gaussian Splatting editing [S1, unofficial]. It builds on previous NeRF editing work like InstructNeRF2NeRF [S1, unofficial]. It is cited alongside independent research like GaussianEditor [S1, unofficial]. The method is part of the broader trend of integrating 2D diffusion models with 3D representations for editing and generation [S1, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
