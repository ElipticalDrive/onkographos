# Training Objective for Fine Representation

Also called: Fine Representation Training Objective, Fine-stage Training Configuration

## Overview
This method defines the training loss configuration for optimizing the fine-stage representation in multi-stage radiance field reconstruction [S2]. It sets itself apart from the coarse stage configuration by using the same loss types but applying a smaller weight to the regularization losses, which empirically leads to slightly better visual quality [S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** The optimized coarse representation, training images, camera poses, and the current fine-stage representation parameters [S1, S2].
- **Outputs:** Updated fine-stage representation parameters [S1, S2].

**Data Structures:**
The fine-stage representation stores density and color attributes in a voxel grid [G]. The exact tensor layout depends on the underlying coarse-to-fine pipeline [S1, S2].

**Steps:**
1. **Sample Points:** Sample points along rays passing through the training views. In Direct Voxel Grid Optimization, points in unknown space are skipped by checking the optimized coarse density, and points with low activated alpha values are skipped using a threshold [S1].
2. **Render:** Compute the rendered color for each ray by volume rendering the fine-stage representation [S1, S2].
3. **Compute Losses:** Calculate the total loss as a weighted sum of the reconstruction loss and regularization losses [S2].
4. **Optimize:** Update the fine-stage representation parameters using gradient descent [S2].

**Formulas:**
The total fine-stage loss is computed as:
$$ \mathcal{L}_{fine} = \mathcal{L}_{rec} + \lambda_{reg}^{fine} \mathcal{L}_{reg} $$
Where:
- $\mathcal{L}_{fine}$ is the total fine-stage training loss [S2].
- $\mathcal{L}_{rec}$ is the reconstruction loss between rendered and ground truth pixels [S2].
- $\mathcal{L}_{reg}$ is the regularization loss [S2].
- $\lambda_{reg}^{fine}$ is the regularization weight for the fine stage [S2].

**Parameters:**
- **Regularization Weight ($\lambda_{reg}^{fine}$):** The weight for regularization losses in the fine stage. It is set to be smaller than the corresponding weight in the coarse stage [S2]. Typical numerical values are not given in the sources.

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [StyleGAN2-based Discriminator Integration](8938-stylegan2-based-discriminator-integration.md)
This method adapts a StyleGAN2 discriminator to evaluate NeRF-rendered images, configured for 64×64 RGB inputs. It is used to enhance perceptual quality by adversarial training, distinguishing between real and rendered images.

### [Test-Time Finetuning](12983-test-time-finetuning.md)
Test-Time Finetuning is a post-sampling optimization step that refines a sampled scene code by minimizing a combined loss of rendering fidelity and a diffusion prior, while keeping the model parameters frozen. It addresses the limitation where reconstruction guidance alone cannot strictly enforce rendering constraints towards faithful reconstruction. It sets itself apart from two-stage generative neural field methods by retaining the prior term during the optimization of the scene code, avoiding the biased and noisy scene codes that result from ignoring this term.

### Geometry-Aware Attention
A learnable module combining spatial (pixel) and geometric (camera) attention to regulate contributions from neighbours and reduce ghosting artifacts from remaining misalignments [S3]. It computes pixel attention weights $\psi_{pix}^{i} \in \mathbb{R}^{w \times h}$ using a module $\mathcal{A}_{pix}$ with two convolutional layers and sigmoid activation, and camera attention weights $\psi_{cam}^{i} \in \mathbb{R}^1$ using a module $\mathcal{A}_{cam}$ with two fully connected layers and sigmoid activation [S3]. The final attention-regulated features are computed as $H_{i \rightarrow k}^{f^{a}} = \psi_{cam}^{i} \times \psi_{pix}^{i} \times H_{i \rightarrow k}^{f^{'}}$ [S3].

### NeuRay Consistency Loss
A loss function enforcing consistency between hitting probabilities derived from the constructed radiance field and those decoded from the NeuRay visibility feature map [S4]. It samples points $p_i$ on a pseudo test ray to compute hitting probability $h_i$ from the radiance field and decodes a distribution $t(z)$ from the NeuRay representation to compute a new hitting probability $\tilde{h}_i = t(z_{i+1}) - t(z_i)$ [S4]. The consistency loss is the cross entropy between $\tilde{h}_i$ and $h_i$: $\ell_{consist}=\frac {1}{K_t}\sum _{i=1}^{K_t} CE(\tilde{h}_i,h_i)$ [S4].

## Operating characteristics
- **Performance:** Using smaller regularization weights in the fine stage leads to slightly better visual quality empirically [S2].
- **Strengths:** Improves high-frequency detail recovery compared to using uniform regularization weights across stages [S2].
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
The method was introduced in the Direct Voxel Grid Optimization paper [S1, S2]. The authors found that using smaller regularization weights in the fine stage leads to slightly better visual quality empirically [S2]. Details on convergence speed or broader adoption in other pipelines are not given in the sources.

## Sources
[S1] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S2] Direct Voxel Grid Optimization: Super-Fast Convergence ..., https://openaccess.thecvf.com/content/CVPR2022/papers/Sun_Direct_Voxel_Grid_Optimization_Super-Fast_Convergence_for_Radiance_Fields_Reconstruction_CVPR_2022_paper.pdf, fetched 2026-10-29
[S3] RoGUENeRF: A Robust Geometry-Consistent Universal Enhancer for NeRF, https://doi.org/10.1007/978-3-031-73254-6_4, fetched 2026-10-29
[S4] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26
