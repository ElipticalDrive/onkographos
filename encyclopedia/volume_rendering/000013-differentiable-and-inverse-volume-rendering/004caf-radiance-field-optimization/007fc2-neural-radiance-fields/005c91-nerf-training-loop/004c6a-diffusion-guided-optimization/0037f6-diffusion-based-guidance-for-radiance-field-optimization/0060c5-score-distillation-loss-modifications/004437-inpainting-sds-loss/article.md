# Inpainting SDS Loss

Also called: LiSDS, Inpainting-based Score Distillation Sampling, SDS loss with scene context

## Overview
Inpainting SDS Loss (LiSDS) is a score distillation method that uses a diffusion inpainting model to generate 3D content conditioned on both a text prompt and existing scene geometry [S1, unofficial][S2]. It solves the problem of incomplete object generation and poor compositional harmony found in vanilla SDS, which often produces isolated parts (e.g., only a head) that fail to integrate with the background [S2]. By conditioning the noise prediction on a binary mask $M$ and the masked rendered image $I_M$, LiSDS ensures the generated object maintains complete geometry and proper pose relative to the scene context [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Radiance field parameters $\Theta$, camera pose, text prompt $y$, binary mask $M$, and current rendered image $I$ [S2].
*   **Output:** Gradient $\nabla_\Theta L$ for updating the radiance field [S2].

**Data Structures:**
*   **Mask $M$:** A binary image of the same resolution as the rendered image, where 1 indicates the region to be inpainted/generated and 0 indicates the background/visible region [S2]. In [S2], $M$ is derived by projecting a 3D bounding box into the camera viewpoint. In [S1, unofficial], $M$ is used to distinguish in-boundary (IB) and out-of-boundary (OB) regions during optimization [S1, unofficial].
*   **Masked Image $I_M$:** The rendered image where pixels outside the mask $M$ are preserved, and pixels inside $M$ are masked (e.g., zeroed or blurred) to provide context for the diffusion model [S2].

**Numbered Steps:**
1.  **Rendering:** Render an image $I$ from the current radiance field $\Theta$ using the current camera pose [G].
2.  **Masking:** Apply the binary mask $M$ to $I$ to create the masked image $I_M$ [S2].
3.  **Noise Addition:** Sample a timestep $t$ and Gaussian noise $\epsilon$. Add noise to $I_M$ to obtain the noisy image $x_t$ (or $I_t$) [G].
4.  **Noise Prediction:** Pass $x_t$, timestep $t$, text embedding $y$, and mask $M$ into a frozen inpainting diffusion model $\epsilon_\phi$. The model predicts the noise $\hat{\epsilon} = \epsilon_\phi(x_t; y, t, M)$ [S1, unofficial].
5.  **Gradient Computation:** Compute the gradient of the loss with respect to $\Theta$ by backpropagating through the diffusion model's noise prediction error and the differentiable renderer [G].

**Formulas:**
The core LiSDS loss is defined as [S1, unofficial]:
$$ L_{iSDS}(\phi, g(\theta)) = \mathbb{E}_{t,\epsilon} \left[ \| \epsilon_\phi(x_t; y, t, M) - \epsilon_t \|_2^2 \right] $$
where:
*   $y$ is the text embedding [S1, unofficial].
*   $M$ is the binary mask [S1, unofficial].
*   $\epsilon_t$ is the actual noise added at timestep $t$ [S1, unofficial].
*   $x_t$ is the noisy image at timestep $t$ [S1, unofficial].
*   $\epsilon_\phi$ is the inpainting diffusion model [S1, unofficial].

The gradient computation for optimization is defined as [S2]:
$$ \nabla_\Theta L_{SDS} = \mathbb{E}_{t,\epsilon,C} \left[ \omega(t) \cdot \left( \epsilon_\phi(I_t; y, I_M, M, t) - \epsilon \right) \frac{\partial I_t}{\partial \Theta} \right] $$
where:
*   $\omega(t)$ is the weighting function (typically dependent on timestep $t$) [S2].
*   $I_t$ is the noisy image at timestep $t$ [S2].
*   $C$ represents the conditioning context (text, mask, masked image) [S2].

**Parameters:**
*   **Mask $M$:** Derived from projecting a 3D bounding box into the camera view [S2] or defined by IB/OB regions [S1, unofficial].
*   **Loss Weights:** In [S1, unofficial], the total loss includes a reliability-guided loss $L_R$ and sparsity loss $L_{sp}$: $L_{total} = \lambda_{iSDS} L_{iSDS} + \delta_R(\theta, \phi) L_R + \lambda_{sp} L_{sp}$. The weight $\delta_R$ is 1 within the IB area and 0 otherwise [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Incomplete Generation:** Vanilla SDS may generate only parts of an object (e.g., a cat's head) if not conditioned on scene context [S2]. LiSDS mitigates this by using the mask to guide the completion of the object [S2].
*   **Texture Continuity:** Standard LiSDS may result in discontinuities between the generated part and the existing image prior [S1, unofficial].
*   **Saturation:** Generated objects may exhibit over-saturation. Saturation loss is sometimes applied to regulate color values [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inpainting_sds_step(radiance_field, camera_pose, text_prompt, mask, diffusion_model, timestep_sampler, noise_sampler):
    # 1. Render image I from radiance field
    I = render_radiance_field(radiance_field, camera_pose)
    
    # 2. Create masked image I_M (preserve outside mask, zero inside)
    I_M = I * (1 - mask)
    
    # 3. Sample timestep and noise
    t = timestep_sampler.sample()
    epsilon = noise_sampler.sample(shape=I_M.shape)
    
    # 4. Add noise to get x_t
    alpha_t, sigma_t = diffusion_model.noise_schedule(t)
    x_t = alpha_t * I_M + sigma_t * epsilon
    
    # 5. Predict noise
    text_embedding = encode_text(text_prompt)
    predicted_noise = diffusion_model.predict_noise(x_t, t, text_embedding, mask)
    
    # 6. Compute loss (MSE between predicted and actual noise)
    # Note: Sources define loss as expectation over t, epsilon; 
    # stochastic optimization samples one pair per step.
    loss = mean((predicted_noise - epsilon) ** 2)
    
    # 7. Compute gradient w.r.t. radiance field parameters
    gradient = compute_gradient(loss, radiance_field)
    return gradient

def render_radiance_field(params, pose):
    # Standard differentiable volume rendering [G]

def encode_text(prompt):
    # Standard text embedding (e.g., CLIP) [G]

def compute_gradient(loss, params):
    # Standard backpropagation through the diffusion model and renderer [G]
```

## Subtopics

### [MVIP-NeRF](11931-mvip-nerf.md)
MVIP-NeRF is a diffusion-based method for multiview-consistent inpainting of Neural Radiance Fields (NeRFs). It solves the problem of reconstructing missing geometry and texture in masked regions of a scene while maintaining consistency across multiple camera views. Unlike prior approaches that rely on independent 2D inpainting per view—often resulting in inconsistencies and poor geometry—MVIP-NeRF jointly optimizes across views. It employs Score Distillation Sampling (SDS) with a text-conditioned diffusion model to guide inpainting in masked regions, alongside RGB reconstruction in visible areas.

### RefFusion
RefFusion inpaints one reference image using an inpainting Latent Diffusion Model (LDM) on both global and locally cropped versions of the reference view [S3]. It utilizes SDS loss to distill learned priors from the adapted LDM into the scene, incorporating a discriminator loss and depth loss to improve the quality of inpainting results [S3]. Quantitative results show RefFusion surpassed all baselines in LPIPSdir (0.4283) compared to NeRF-In (0.4884), SPIn-NeRF (SD) (0.5701), SPIn-NeRF (LaMa) (0.4654), Inpaint3D (0.5150), Reference-guided inpainting (SDV2) (0.4532), and Reference-guided inpainting (SDXL) (0.4453) [S3].

### Random Patch Refinement
A refinement step applied during the last 10% of training to improve texture and color continuity by masking foreground patches and optimizing them with LiSDS, excluding the Reliability-guided loss ($L_R$) [S1, unofficial]. During the final 10% of training, if an in-boundary view is sampled, the Reliability-guided loss ($L_R$) is excluded, and a random patch is given to the foreground to refine the corresponding part with the Inpainting SDS Loss ($L_{iSDS}$) [S1, unofficial]. This process results in the color and texture of the generated 3D object becoming more similar to the part generated by the LiSDS, while maintaining the overall shape and content of the image prior [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Similar to vanilla SDS, as it involves one forward pass through the diffusion model per optimization step [G].
*   **Memory Complexity:** Not given in the sources. Requires storing the mask $M$ and potentially the masked image $I_M$ [G].
*   **Performance:** LiSDS generates complete objects with proper poses that seamlessly integrate with the scene, outperforming vanilla SDS which often generates incomplete parts [S2]. GO-NeRF using LiSDS achieved an average CLIP score of 74.6, significantly outperforming baselines like Blended-NeRF (63.0) and Spin-NeRF (60.8) [S2].
*   **Strengths:** Ensures harmonized composition with existing scene context; generates complete objects; maintains texture continuity with refinement steps [S1, unofficial][S2].
*   **Limitations:** Requires a high-quality inpainting diffusion model; may require additional losses (sparsity, saturation) for optimal results; refinement step adds complexity to the training loop [S1, unofficial][S2].
*   **When to use:** When generating 3D objects that need to be composited into an existing scene or when inpainting missing regions in a NeRF [S2].
*   **When not to use:** When generating a standalone object without scene context (vanilla SDS may suffice); when computational resources are extremely limited (additional losses and refinement steps increase complexity) [S2].

## Background
Inpainting SDS Loss was introduced to address the limitations of vanilla SDS in generating 3D objects that harmonize with existing scenes [S2]. Vanilla SDS often produces incomplete objects (e.g., only a cat's head) that fail to composite properly [S2]. LiSDS leverages the power of 2D inpainting diffusion models to guide 3D generation [S1, unofficial][S2]. The method was proposed in DITTO-NeRF [S1, unofficial] and GO-NeRF [S2]. DITTO-NeRF introduced LiSDS with a refinement step for texture continuity [S1, unofficial]. GO-NeRF applied LiSDS for generating objects in VR content creation, emphasizing scene context and geometry [S2]. RefFusion [S3] further adapted inpainting LDMs for 3D scene editing.

## Sources
[S1] DITTO-NeRF: Diffusion-based Iterative Text To Omni-directional 3D Model, https://arxiv.org/abs/2304.02827v1, fetched 2026-10-26 (unofficial)
[S2] GO-NeRF: Generating Objects in Neural Radiance Fields for Virtual Reality Content Creation, https://doi.org/10.1109/tvcg.2025.3549558, fetched 2026-10-29
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
