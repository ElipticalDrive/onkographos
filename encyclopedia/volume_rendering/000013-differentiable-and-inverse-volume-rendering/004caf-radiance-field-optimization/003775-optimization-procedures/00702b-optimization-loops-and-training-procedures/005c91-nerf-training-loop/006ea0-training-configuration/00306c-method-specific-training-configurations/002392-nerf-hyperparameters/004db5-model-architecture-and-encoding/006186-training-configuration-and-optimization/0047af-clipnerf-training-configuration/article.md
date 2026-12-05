# CLIPNeRF Training Configuration

Also called: Absolute Directional CLIP Loss, CLIPNeRF Hyperparameters, CLIPNeRF Implementation, Directional CLIP Loss, Relative Directional CLIP Loss, StyleGAN-NADA CLIP Loss

## Overview
CLIPNeRF training configuration enables text-guided stylization of Neural Radiance Fields (NeRFs) by optimizing the radiance field to match the semantic trajectory of a target text prompt in CLIP embedding space [S2]. It distinguishes itself from standard photometric NeRF training by replacing or augmenting the pixel-wise MSE loss with directional CLIP losses, which enforce semantic alignment rather than color fidelity [S2]. The method addresses the intractability of high-resolution differentiable rendering by utilizing efficient patch-based sampling [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained NeRF model (MLP parameters), a source image $I_{src}$ (optional, for relative loss), a target text prompt $t_{tgt}$, and a source text prompt $t_{src}$ (optional, for relative loss).
*   **Outputs:** Updated NeRF MLP weights.

**Data Structures:**
*   **NeRF MLP:** Dual-branch MLP predicting density $\sigma$ and color $\mathbf{c}$ [13550-model-architecture-and-encoding.md].
*   **CLIP Encoder:** ViT-B/32 architecture [S1].
*   **Patch Buffer:** Stores rendered $128 \times 128$ image patches.

**Parameters:**
*   **Iterations:** 500 [S1].
*   **Optimizer:** Adam, learning rate $\eta = 0.0001$ [S1].
*   **Patch Size:** $128 \times 128$ pixels [S1].
*   **Ray Sampling Stride:** 5 within the patch, creating a receptive field of $640 \times 640$ on the original image [S1].
*   **Importance Sampling Points:** 16 per ray during patch rendering [S1].
*   **Fine MLP Samples:** 80 total (64 coarse + 16 fine) [S1].
*   **Density Freezing:** Sub-parameters related to density $\sigma$ are frozen; only color $\mathbf{c}$ and other non-density parameters are updated [S1].

**Algorithm Steps:**
1.  **Initialize:** Load pre-trained NeRF and CLIP ViT-B/32 encoder [S1].
2.  **Sample Ray:** For each training iteration, select a random pose from the training dataset [S1].
3.  **Render Patch:**
    *   Define a $128 \times 128$ patch centered on the view.
    *   Sample rays through the patch with stride 5 [S1].
    *   Perform volume rendering using importance sampling (16 points) and fine sampling (64 points) to compute color $\mathbf{c}$ [S1].
    *   *Note:* Naive full-resolution differentiable rendering is avoided due to memory constraints [S1].
4.  **Encode:** Pass the rendered patch $I_{tgt}$ through the CLIP image encoder $\mathcal{E}_i$ to get embedding $\mathbf{e}_i = \mathcal{E}_i(I_{tgt})$ [S2]. Pass the target text prompt $t_{tgt}$ through the CLIP text encoder $\mathcal{E}_t$ to get $\mathbf{e}_t = \mathcal{E}_t(t_{tgt})$ [S2].
5.  **Compute Loss:** Calculate the directional CLIP loss. Two variants exist:
    *   **Absolute Directional CLIP Loss:** Measures cosine similarity between the rendered image and the target text [S2].
        $$ \mathcal{L}_{dir} = 1 - \langle \hat{\mathbf{e}}_i(I_{tgt}), \hat{\mathbf{e}}_t(t_{tgt}) \rangle $$
        where $\hat{\mathbf{e}}$ denotes normalized embeddings [S2].
    *   **Relative Directional CLIP Loss:** Measures the trajectory from source to target in CLIP space, using source image $I_{src}$ and source text $t_{src}$ [S2].
        $$ \mathcal{L}_{dir} = 1 - \langle \hat{\mathbf{e}}_i(I_{tgt}) - \hat{\mathbf{e}}_i(I_{src}), \hat{\mathbf{e}}_t(t_{tgt}) - \hat{\mathbf{e}}_t(t_{src}) \rangle $$
        [S2].
6.  **Optimize:** Minimize $\mathcal{L}_{dir}$ (or negative cosine similarity) using Adam [S1]. Update only the non-density parameters of the NeRF [S1].
7.  **Repeat:** Iterate for 500 steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clipnerf_train_step(nerf_model, clip_encoder, patch_size=128, stride=5, 
                        samples_per_ray=80, lr=0.0001, iterations=500):
    optimizer = Adam(nerf_model.parameters(), lr=lr)
    
    # Freeze density-related parameters if required by implementation
    # [G] Implementation detail: identify density branches in MLP and set requires_grad=False
    
    for step in range(iterations):
        # 1. Sample random pose from training dataset
        pose = sample_random_pose()
        
        # 2. Render patch
        # Rays are sampled with stride 'stride' within the patch
        rays = generate_rays(pose, patch_size, stride)
        
        # Volume rendering with importance sampling
        # [G] Assumes standard NeRF volume rendering function
        rendered_patch = render_patch(nerf_model, rays, num_samples=samples_per_ray)
        
        # 3. Encode with CLIP
        # [G] CLIP expects normalized input; assume preprocessing handles this
        img_emb = clip_encoder.encode_image(rendered_patch)
        text_emb = clip_encoder.encode_text(target_prompt)
        
        # 4. Compute Loss (Absolute Directional)
        # Normalize embeddings
        img_emb_norm = normalize(img_emb)
        text_emb_norm = normalize(text_emb)
        
        # Cosine similarity
        similarity = dot_product(img_emb_norm, text_emb_norm)
        
        # Loss is 1 - similarity (minimizing loss maximizes similarity)
        loss = 1.0 - similarity
        
        # 5. Backpropagate
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    return nerf_model
```

**Edge Cases and Pitfalls:**
*   **Mode Collapse:** The absolute directional CLIP loss can cause mode collapse, reducing generation diversity [S2].
*   **Weak Stylization:** Directional loss alone may struggle to reach sufficient stylization magnitude, resulting in weak style transfer [S2].
*   **Memory Constraints:** Rendering high-resolution images differentially is intractable; patch-based rendering is required [S1].
*   **Local Inconsistency:** Global contrastive losses may lead to uneven stylization (e.g., excess on some parts, insufficiency on others) because CLIP focuses on distinguishable regions [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of iterations (500) and patch rendering cost. Patch rendering is significantly faster than full-image rendering.
*   **Memory Complexity:** Proportional to the patch size ($128 \times 128$) and sampling density (80 samples/ray), avoiding full-resolution buffer allocation [S1].
*   **Strengths:** Enables text-driven stylization without requiring paired image data; computationally efficient via patch rendering [S1, S2].
*   **Limitations:** May produce inconsistent stylization across the scene; absolute loss risks mode collapse; magnitude of style transfer may be insufficient without additional contrastive mechanisms [S2].
*   **When to use:** Text-guided NeRF editing/stylization where semantic alignment is prioritized over photometric accuracy [S2].
*   **When not to use:** When high-fidelity photometric reconstruction is required or when full-scene uniform stylization is critical without post-processing [S2].

## Background
The CLIPNeRF training configuration originates from the work on text-driven NeRF stylization. The absolute directional CLIP loss was first designed for face image editing in StyleCLIP [S2] and extended to generative NeRF editing in CLIP-NeRF [Wang et al. 2021a, cited in S2]. The relative directional loss was proposed to address mode collapse and diversity issues observed in StyleGAN-NADA [Gal et al. 2021, cited in S2]. The specific implementation details (patch rendering, density freezing) are documented in the context of feature field distillation for NeRF editing [S1].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S2] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26
