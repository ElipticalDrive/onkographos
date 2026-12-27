# CLIPNeRF Training Configuration

Also called: Absolute Directional CLIP Loss, CLIPNeRF Hyperparameters, CLIPNeRF Implementation, Directional CLIP Loss, Relative Directional CLIP Loss, StyleGAN-NADA CLIP Loss

## Overview
CLIPNeRF training configuration defines the optimization procedure for text-guided stylization of Neural Radiance Fields (NeRFs) by minimizing the negative cosine similarity between rendered images and text prompts in the CLIP embedding space [S1]. It distinguishes itself from standard photometric NeRF training by replacing or augmenting pixel-wise color loss with directional constraints in high-dimensional semantic space, enabling style transfer without explicit 3D style labels [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained NeRF model, a source image $I_{src}$ (optional, for relative loss), a target text prompt $t_{tgt}$, and a source text prompt $t_{src}$ (optional) [G].
*   **Outputs:** Updated NeRF MLP weights that produce stylized renderings consistent with $t_{tgt}$ [G].

**Data Structures:**
*   **NeRF MLP:** Standard multi-layer perceptron mapping 3D coordinates and viewing directions to color and density. Parameters are divided into density-related and color-related sub-parameters [S1].
*   **CLIP Encoder:** ViT-B/32 architecture, frozen during training, used to embed images and text into a shared latent space [S1].
*   **Patch Buffer:** Stores rendered $128 \times 128$ pixel patches for memory-efficient processing [S1].

**Numbered Steps:**
1.  **Initialization:** Load the pre-trained NeRF and freeze the sub-parameters related to density to preserve geometry while allowing color/style changes [S1]. Initialize the Adam optimizer with a learning rate of $0.0001$ [S1].
2.  **Ray Sampling:** For each training step, randomly sample a camera pose from the training dataset [S1]. Within this view, define a $128 \times 128$ pixel patch [S1]. To cover a wider receptive field, sample rays with a stride interval of 5, effectively covering a $640 \times 640$ region of the original image [S1].
3.  **Volume Rendering:** Render the patch by querying the NeRF along the sampled rays [S1]. Use importance sampling with only 16 points per ray for efficiency [S1]. The fine MLP uses a total of 80 samples (64 coarse + 16 fine) [S1].
4.  **Embedding:** Pass the rendered patch $I_{tgt}$ through the frozen CLIP image encoder $\hat{\mathcal{E}}_i$ to obtain the image embedding $\hat{\mathcal{E}}_i(I_{tgt})$ [S2]. Encode the target text prompt $t_{tgt}$ using the CLIP text encoder $\hat{\mathcal{E}}_t$ to get $\hat{\mathcal{E}}_t(t_{tgt})$ [S2].
5.  **Loss Calculation:** Compute the directional CLIP loss [S2]. Two variants exist:
    *   **Absolute Directional Loss:** Measures cosine similarity between the rendered image and the target text [S2]:
        $$ \mathcal{L}_{dir} = 1 - \langle \hat{\mathcal{E}}_i(I_{tgt}), \hat{\mathcal{E}}_t(t_{tgt}) \rangle $$
    *   **Relative Directional Loss:** Measures the trajectory from source to target in CLIP space, using a source image $I_{src}$ and source text $t_{src}$ [S2]:
        $$ \mathcal{L}_{dir} = 1 - \langle \hat{\mathcal{E}}_i(I_{tgt}) - \hat{\mathcal{E}}_i(I_{src}), \hat{\mathcal{E}}_t(t_{tgt}) - \hat{\mathcal{E}}_t(t_{src}) \rangle $$
6.  **Optimization:** Minimize $\mathcal{L}_{dir}$ using the Adam optimizer [S1]. Update only the color-related MLP parameters [S1].
7.  **Iteration:** Repeat for 500 iterations [S1].

**Parameters:**
*   **Iterations:** 500 [S1].
*   **Optimizer:** Adam, learning rate $0.0001$ [S1].
*   **Patch Size:** $128 \times 128$ pixels [S1].
*   **Ray Stride:** 5 (within the patch) [S1].
*   **Sampling Points:** 16 importance samples per ray; 64 coarse + 16 fine samples in the MLP [S1].
*   **Text Encoder:** CLIP ViT-B/32 [S1].

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** Naive differentiable rendering of high-resolution images is intractable due to memory limits; patch-based rendering is required [S1].
*   **Mode Collapse:** The absolute directional CLIP loss can cause mode collapse, reducing generation diversity [S2].
*   **Weak Stylization:** The loss may struggle to reach sufficient stylization magnitude, resulting in weak style transfer because it ignores vector magnitude [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of iterations (500) and the number of rays sampled per patch [G]. The use of patch-based rendering reduces memory complexity compared to full-image rendering [S1].
*   **Memory Complexity:** Significantly reduced by rendering $128 \times 128$ patches instead of full resolution images [S1]. Importance sampling is limited to 16 points per ray to further save memory [S1].
*   **Strengths:** Enables text-driven stylization without 3D annotations; efficient memory usage via patch rendering [S1].
*   **Limitations:** Risk of mode collapse with absolute loss; potential for insufficient stylization magnitude; geometry is frozen, so style changes do not affect structure [S1, S2].
*   **When to use:** When text-guided style transfer is required for a NeRF and computational resources are limited [S1].
*   **When not to use:** When high diversity in stylization is critical (use relative loss or other methods) or when geometry modification is desired [S2].

## Background
The CLIPNeRF training configuration originates from the work on text-driven NeRF stylization, specifically extending ideas from StyleCLIP and StyleGAN-NADA to 3D scenes [S2]. The absolute directional CLIP loss was first designed for face image editing in StyleCLIP [Patashnik et al. 2021] and extended to generative NeRF editing in CLIP-NeRF [Wang et al. 2021a] [S2]. The relative directional loss was proposed to address mode collapse and insufficient magnitude issues observed in StyleGAN-NADA [Gal et al. 2021] [S2]. The specific implementation details (patch rendering, 500 iterations) are documented in the context of feature field distillation for NeRF editing [S1].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S2] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26
