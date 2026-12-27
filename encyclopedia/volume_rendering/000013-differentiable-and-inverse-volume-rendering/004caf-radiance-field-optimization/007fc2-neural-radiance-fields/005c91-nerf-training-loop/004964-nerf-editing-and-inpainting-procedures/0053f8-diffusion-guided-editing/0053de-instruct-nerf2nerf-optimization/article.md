# Instruct-NeRF2NeRF Optimization

Also called: Instruct-NeRF2NeRF optimization process, NeRF Editing via Diffusion Guidance

## Overview
Instruct-NeRF2NeRF optimizes a pre-trained Neural Radiance Field (NeRF) to reflect semantic editing instructions provided by a user, such as "turn the man into a bear" [S1]. It differs from sibling methods like RePaint-NeRF and Customize your NeRF by utilizing InstructPix2Pix, a text-conditioned image editing model, as the external prior source rather than raw text-to-image score distillation or semantic segmentation masks [S1]. This approach allows for high-fidelity, instruction-based 3D scene manipulation by backpropagating the gradient of the difference between a rendered NeRF view and its edited counterpart [S1].

## How it works
**Inputs:**
1.  A pre-trained NeRF model $f_\theta$, initialized using the 'nerfacto' model from NeRFStudio, trained for 30,000 iterations on the input scene [S1].
2.  An edit instruction (text prompt) describing the desired modification [S1].
3.  Guidance weights for the underlying image editing model: image classifier-free guidance weight $s_I$ and text classifier-free guidance weight $s_T$ [S1].

**Outputs:**
An optimized NeRF model $f_{\theta'}$ that reflects the edit [S1].

**Data Structures:**
*   **NeRF Model:** Standard MLP-based representation mapping $(\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G].
*   **Optimizer State:** Re-initialized before the editing loop begins [S1].
*   **Diffusion Model:** InstructPix2Pix, accessed via the Diffusers library [S1].

**Parameters:**
*   $s_I$: Image classifier-free guidance weight. Typical values: $1.3$ to $1.75$ [S1].
*   $s_T$: Text classifier-free guidance weight. Typical values: $6.5$ to $12.5$ [S1].
*   Iteration count: Subjective termination. $3,000–4,000$ iterations for small scenes (<100 input images); $7,000–8,000$ iterations for larger scenes (>200–300 input images) [S1].

**Algorithm:**
1.  **Initialization:** Load the pre-trained NeRF. Re-initialize the NeRF optimizers [S1].
2.  **Iteration Loop:** For each optimization step $t$:
    a.  **Ray Sampling:** Sample a single camera view (rays) from the current NeRF configuration [S1].
    b.  **Rendering:** Render the image $I_{render}$ from the sampled view using the NeRF [S1].
    c.  **Image Editing:** Pass $I_{render}$, the edit instruction, and guidance weights $(s_I, s_T)$ to InstructPix2Pix to generate the edited image $I_{edit}$ [S1].
    d.  **Loss Calculation:** Compute the pixel-wise difference between $I_{edit}$ and $I_{render}$ [S1].
    e.  **Backpropagation:** Backpropagate the loss through the NeRF to update parameters $\theta$ [S1].
3.  **Termination:** Stop after the specified iteration count [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def instruct_nerf2nerf_edit(nerf_model, edit_instruction, s_I, s_T, num_iterations):
    """
    Optimizes a NeRF using InstructPix2Pix guidance.
    
    Args:
        nerf_model: Pre-trained NeRF model (nerfacto from NeRFStudio).
        edit_instruction: String prompt for the desired edit.
        s_I: Image classifier-free guidance weight.
        s_T: Text classifier-free guidance weight.
        num_iterations: Number of optimization steps.
        
    Returns:
        Optimized NeRF model.
    """
    # Re-initialize optimizers as per source [S1]
    nerf_model.reinitialize_optimizers()
    
    # Load InstructPix2Pix model from Diffusers library [S1]
    # Note: Implementation details of the Diffusers API are abstracted here.
    # The model takes an image, prompt, and guidance weights.
    edit_model = load_instruct_pix2pix_model()
    
    for step in range(num_iterations):
        # 1. Render a single view from the current NeRF [S1]
        # random_view() returns camera parameters or ray origins/directions
        view_params = random_view(nerf_model.scene_bounds)
        rendered_image = nerf_model.render(view_params)
        
        # 2. Generate edited image using InstructPix2Pix [S1]
        # The model performs classifier-free guidance using s_I and s_T
        edited_image = edit_model(
            image=rendered_image,
            prompt=edit_instruction,
            guidance_scale_image=s_I,
            guidance_scale_text=s_T
        )
        
        # 3. Compute loss between rendered and edited image [S1]
        # Mean Squared Error is implied by "difference" in standard NeRF optimization
        loss = mean_squared_error(rendered_image, edited_image)
        
        # 4. Backpropagate to update NeRF parameters [S1]
        loss.backward()
        nerf_model.optimizer.step()
        nerf_model.optimizer.zero_grad()
        
    return nerf_model
```

**Edge Cases and Pitfalls:**
*   **Convergence:** The process lacks a single convergence point because the diffusion model produces temporally varying images during optimization. The edit type and strength vary over training, requiring subjective termination [S1].
*   **Texture Blurriness:** Using Stable Diffusion's autoencoder on input images before NeRF training causes gradual texture blurriness. The autoencoder creates locally similar but non-3D-consistent textures [S1].
*   **Artifacts:** Single-view diffusion guidance can cause artifacts like double faces on added objects [S1].
*   **View Inconsistency:** Edit instructions may only be relevant to certain camera views, causing inconsistent or absent edits in other views (e.g., if the subject is not visible in all angles) [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of optimization iterations. Each iteration requires one NeRF forward pass (ray marching) and one InstructPix2Pix inference pass [S1].
*   **Memory Complexity:** Dominated by the storage of the NeRF model parameters and the InstructPix2Pix diffusion model weights in memory [S1].
*   **Performance:** Requires significant computational resources due to the dual-model nature (NeRF + Diffusion). Optimization typically runs for 3,000–8,000 iterations depending on scene size [S1].
*   **Strengths:** High-fidelity semantic editing; leverages powerful 2D image editing priors (InstructPix2Pix) without requiring 3D-aware diffusion models [S1].
*   **Limitations:** Cannot perform large spatial manipulations; may fail to bind instructions to specific objects; struggles with adding/removing large objects; prone to texture blurring and view inconsistencies [S1].

## Background
Instruct-NeRF2NeRF was introduced by [S1] as a method to edit 3D scenes using natural language instructions. It builds upon the InstructPix2Pix model [S1], adapting its image-editing capabilities to the 3D domain via differentiable rendering. The method inherits limitations from both InstructPix2Pix (binding, spatial manipulation) and DreamFusion (autoencoder artifacts) [S1].

## Sources
[S1] Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions, https://instruct-nerf2nerf.github.io/, fetched 2026-10-28
