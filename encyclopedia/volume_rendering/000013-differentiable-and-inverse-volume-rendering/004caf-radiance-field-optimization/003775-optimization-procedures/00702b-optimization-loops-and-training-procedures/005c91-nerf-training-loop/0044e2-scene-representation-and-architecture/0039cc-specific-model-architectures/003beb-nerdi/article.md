# NeRDi


## Overview
NeRDi is a single-view synthesis model that leverages general image priors from a pre-trained 2D diffusion model to optimize a Neural Radiance Field (NeRF) [S3]. It solves the ambiguity inherent in single-view reconstruction by minimizing the diffusion loss of rendered arbitrary views under the constraint of the input image [S3]. Unlike traditional NeRF variants that rely on multi-view consistency or explicit geometric supervision alone, NeRDi uses semantic guidance and geometric regularization to ensure multi-view consistency and structural correctness [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A single input image $I_{in}$ of a scene.
*   **Output:** A NeRF model (implicitly defined by MLPs) capable of rendering novel views of the scene.

**Data Structures:**
*   **NeRF Representation:** Standard volumetric representation mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{v}$ to color $\mathbf{c}$ and density $\sigma$ [S3].
*   **Semantic Guides:** Two text embeddings derived from the input image:
    *   $s_0$: Image title containing overall semantics [S2].
    *   $s^*$: Text embedding extracted from the input image, capturing visual clues [S2].
*   **Depth Map:** Estimated depth map $D$ for the input view, used for geometric loss [S2].

**Parameters:**
*   **Diffusion Model:** Pre-trained image diffusion model (e.g., Stable Diffusion) [S3].
*   **Visual Language Model:** Pre-trained model used to extract $s^*$ [S2].
*   **Optimization:** Gradient descent on the NeRF parameters [S3].

**Numbered Steps:**
1.  **Semantic Guidance Extraction:** Given the input image $I_{in}$, use a pre-trained visual language model to generate two language guides: the image title $s_0$ and the visual clue embedding $s^*$ [S2].
2.  **View Rendering:** Sample rays from the camera pose of the input image and arbitrary novel view poses. Render color $\mathbf{c}$ and depth $D_{rendered}$ using the current NeRF parameters [S3].
3.  **Diffusion Loss Calculation:** Compute the diffusion loss by conditioning the pre-trained diffusion model on the semantic guides $s_0$ and $s^*$ [S2]. The loss is minimized when the rendered views are consistent with the prior knowledge encoded in the diffusion model [S3].
4.  **Geometric Regularization:** Estimate the depth map $D_{input}$ for the input view (using an external depth estimator or similar) and compute a geometric loss between $D_{input}$ and the rendered depth $D_{rendered}$ to regularize the underlying 3D geometry [S2].
5.  **Optimization:** Update NeRF parameters to minimize the combined loss:
    $$ L = L_{diffusion} + \lambda L_{geo} $$
    where $L_{diffusion}$ is the diffusion loss and $L_{geo}$ is the geometric loss [S2, S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nerdi_train(input_image, diffusion_model, visual_language_model, nerf_model, input_view_pose, novel_view_pose):
    # Step 1: Extract semantic guides
    s0 = visual_language_model.get_title(input_image)
    s_star = visual_language_model.extract_embedding(input_image)

    # Step 2: Estimate input depth for geometric loss
    # Source [S2] mentions "estimated depth mapping" but does not specify the estimator.
    # Implementation requires an external depth estimation module [G].
    depth_input = external_depth_estimator(input_image)  # External depth estimation step not specified in sources [G]

    # Step 3: Optimization loop
    num_iterations = 1000  # Not given in sources [G]
    lambda_geo = 1.0       # Not given in sources [G]

    for iteration in range(num_iterations):
        # Render from input view and random novel views
        color_input, depth_input_rendered = nerf_model.render(input_view_pose)
        color_novel, depth_novel_rendered = nerf_model.render(novel_view_pose)

        # Compute Diffusion Loss
        # Condition diffusion model on s0 and s_star, compare with rendered images [S2, S3]
        loss_diffusion = diffusion_model.compute_loss(
            images=[color_input, color_novel],
            condition_s0=s0,
            condition_s_star=s_star
        )

        # Compute Geometric Loss
        # L1 loss between estimated and rendered depth [S2]
        loss_geo = sum(abs(depth_input[i] - depth_input_rendered[i]) for i in range(len(depth_input))) / len(depth_input)

        # Total Loss
        total_loss = loss_diffusion + lambda_geo * loss_geo

        # Update NeRF parameters
        nerf_model.update_gradients(total_loss)

    return nerf_model
```

**Edge Cases and Pitfalls:**
*   **Depth Estimation Accuracy:** The geometric loss relies on accurate depth estimation for the input image. Inaccurate estimates may reduce the effectiveness of geometric regularization [G].
*   **Semantic Ambiguity:** If the visual language model fails to capture key visual clues in $s^*$, the diffusion prior may guide the NeRF towards incorrect semantics [S2].
*   **Single-View Ambiguity:** Without sufficient regularization, the NeRF may still suffer from ambiguities in unobserved areas, though NeRDi mitigates this via diffusion priors [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to multi-view NeRFs because it operates on a single view [S3]. However, each iteration requires rendering and diffusion model inference, which is computationally intensive [S3].
*   **Memory Complexity:** Requires memory for the NeRF model, the diffusion model, and the visual language model [S2, S3].
*   **Measured Performance:** On the DTU dataset, NeRDi achieves a PSNR twice as high as traditional NeRF [S2].
*   **Strengths:** Robust zero-shot generalization to out-of-distribution datasets and real-world images; improves multi-view content consistency; suitable for single-view synthesis [S1, S2].
*   **Limitations:** Struggles with high-resolution details due to the MLP's limitation in capturing high-frequency details; requires pre-trained models (diffusion and visual language) [S2].
*   **When to Use:** Single-view synthesis where multi-view data is unavailable; scenes requiring semantic consistency and generalization [S1, S3].
*   **When Not to Use:** High-resolution rendering where standard MLPs struggle with high-frequency details [S2].

## Background
*   **Origin:** NeRDi was proposed by Deng et al. in 2023 [S3].
*   **History:** It builds on the concept of using diffusion models for image generation and applies it to the NeRF optimization framework [S3]. It addresses the limitations of traditional NeRF in single-view scenarios by incorporating general image priors [S3].
*   **Usage:** Used in novel view synthesis, particularly for single-view inputs, and in applications requiring semantic understanding of 3D scenes [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
