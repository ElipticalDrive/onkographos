# NeuralLift-360


## Overview
NeuralLift-360 lifts a single in-the-wild 2D photo to a 3D object with 360° views by combining a depth-aware neural radiance representation (NeRF) with denoising diffusion models [S1]. It solves single-image 3D reconstruction ambiguity by using a generative prior to hallucinate unseen views while a ranking loss on rough depth estimates mitigates geometric errors [S1]. It differs from standard NeRF training by integrating a diffusion-based prior distillation loss and CLIP-guided sampling instead of relying solely on multi-view consistency or explicit geometry supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A single reference image $\mathbf{y} \in \mathbb{R}^N$ and an optional text description $\mathbf{z} \in \mathbb{R}^D$ [S1].
*   **Output:** A 3D scene representation $\mathbf{V}$, realized as the parameters of a NeRF network that can render novel views [S1].

**Data Structures:**
The method builds upon Instant-NGP [S1]. The core data structure is a multiresolution hash table implemented in CUDA, which maps 3D coordinates to feature vectors to infer density $\sigma$ and color $\mathbf{c}$ [S1]. The hash table structure details (table sizes, hash function specifics) are not given in the sources [S1].

**Training Framework:**
The training supervision consists of two parts: a prior distillation loss from a generative diffusion model and a straight loss on the given image [S1]. A domain adaptation technique adapts the diffusion prior to in-the-wild images [S1].

**Step-by-Step Method:**
1.  **NeRF Rendering:** For a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the ray direction, query the hash-based NeRF for density $\sigma(\mathbf{r}(t))$ and color $\mathbf{c}(\mathbf{r}(t), \mathbf{d})$ at sampled points along the ray from near plane $t_n$ to far plane $t_f$ [S1].
2.  **Volume Rendering:** Compute the accumulated color $\mathcal{C}(\mathbf{r})$ using standard volume rendering integration [S1]:
    $$ \mathcal{C}(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{d}) dt $$
    where the transmittance $T(t)$ is defined as:
    $$ T(t) = \exp\left(-\int_{t_n}^t \sigma(\mathbf{r}(s)) ds\right) $$
    The continuous integral is estimated using quadrature [S1].
3.  **Diffusion Prior Distillation:** Derive a prior distillation loss from a generative diffusion model [S1]. The diffusion model estimates noise $\epsilon$ from noisy inputs $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \epsilon$, where $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ [S1]. The diffusion model optimization follows the weighted evidence lower bound (ELBO) [S1]:
    $$ \mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E} \left[ w(t) \| \epsilon_\theta(\alpha_t \mathbf{x}_0 + \sigma_t \epsilon; t) - \epsilon \|_2^2 \right] $$
    In practice, the weighting function $w(t)$ is set to 1 [S1]. CLIP-guided sampling provides coherent guidance from the text description $\mathbf{z}$ and reference image $\mathbf{y}$ to the diffusion process [S1].
4.  **Ranking Loss for Depth:** Obtain a rough depth estimation for the reference image using a pre-trained depth estimator [S1]. Extract relative ranking information from this rough depth map instead of using absolute depth values directly [S1]. Compute a ranking loss $\mathcal{L}_{\text{ranking}}$ based on the relative depth ordering of pixels in the rendered NeRF views compared to the rough depth ranking to mitigate geometry errors common in wild depth estimations [S1].
5.  **Straight Loss:** Compute a straight loss on the given reference image $\mathbf{y}$ [S1].
6.  **Optimization:** Minimize the combined loss comprising the prior distillation loss, the straight loss, and the ranking loss [S1]. Update the NeRF parameters (hash table features) to lift the 2D image to a 3D representation [S1].

**Parameters:**
*   $w(t) = 1$ for the diffusion ELBO weighting [S1].
*   Instant-NGP multiresolution hash table parameters (e.g., number of resolutions, hash table sizes) are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Rough Depth Errors:** Using absolute depth from wild estimators can lead to significant geometry errors; the ranking loss is specifically designed to mitigate this [S1].
*   **Domain Gap:** The diffusion prior may not naturally align with in-the-wild images without domain adaptation [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Strengths:** Can reconstruct 3D objects from a single in-the-wild image; leverages strong generative priors for unseen views; robust to noisy depth estimates via ranking loss [S1].
*   **Limitations:** Relies on the quality of the pre-trained depth estimator and diffusion model; computational cost of integrating diffusion models is high [S1].
*   **When to use:** When only a single image is available and a 360° view synthesis is required, especially for in-the-wild objects [S1].
*   **When not to use:** Not given in the sources. [G]

## Background
NeuralLift-360 was proposed in the paper "NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views" [S1]. It builds on [NeRF Network Query with Hashed Embeddings](3107-nerf-network-query-with-hashed-embeddings.md) for efficient NeRF rendering [S1] and integrates concepts from denoising diffusion models and CLIP for generative guidance [S1]. The method addresses the long-standing problem of creating 3D content from minimal input, aiming to ease workflows for 3D artists and XR designers [S1].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
