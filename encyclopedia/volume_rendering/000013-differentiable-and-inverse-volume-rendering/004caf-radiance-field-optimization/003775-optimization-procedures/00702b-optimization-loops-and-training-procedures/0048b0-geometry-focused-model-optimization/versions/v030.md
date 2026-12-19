# Geometry Focused Model Optimization


## Overview
Geometry Focused Model Optimization stabilizes the joint optimization of geometry and material properties in differentiable radiance-field models [S2]. It addresses the strong mutual dependency and gradient noise between geometric primitives and shading parameters, which typically causes noisy geometry and poor view synthesis [S2]. It sets itself apart from standard end-to-end training by introducing structural relaxations or staged shading to decouple these factors, ensuring stable gradient transfer to the geometry [S1, unofficial][S2].

## How it works
### Inputs and Outputs
*   **Inputs:** Scene parameters $\theta$ (Gaussian positions, covariances, material properties), camera poses, training images [S1, unofficial][S2].
*   **Outputs:** Optimized scene representation with stable geometry and accurate material appearance [S2].

### Data Structures
*   **Gaussian Primitives:** Each primitive $i$ stores position $\mathbf{p}_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and material parameters (e.g., base color, roughness) [S1, unofficial].
*   **Compensation Factors:** Learnable scalar or vector parameters $\gamma$ introduced to approximate the decoupled material response during training [S2].

### Steps
1.  **Initial Stage (Per-Gaussian Shading):** In the early training phase, bypass complex pixel-level shading to avoid disturbing geometry gradient directions [S1, unofficial]. Apply the rendering equation directly to each Gaussian primitive to compute outgoing radiance $L_i$ using its local material and geometry properties [S1, unofficial]. Alpha-blend these $L_i$ values during rasterization to produce the final image [S1, unofficial]. This design ensures gradients are effectively transferred back to the Gaussian primitives [S1, unofficial].
2.  **Geometry-Material Decoupling (Relaxation):** Apply an approximation to decouple the strong mutual dependency between geometry and material optimization [S2]. Introduce learnable compensation factors $\gamma$ during training and testing to approximate the coupled effect [S2]. Remove the approximation and compensation factors only for baseline comparison [S2].
3.  **Loss Computation:** Compute the photometric loss $\mathcal{L}$ between the rendered image and ground truth [S2].
4.  **Backward Pass:** Compute gradients $\nabla_\theta \mathcal{L}$ via automatic differentiation [Parent](5622-optimization-loops-and-training-procedures.md). The decoupling approximation prevents geometry gradients from being corrupted by material update noise [S2].
5.  **Parameter Update:** Update $\theta$ using an optimizer (e.g., Adam) [Parent](5622-optimization-loops-and-training-procedures.md).

### Pitfalls
*   **Strong Dependency:** Without the decoupling approximation, the mutual dependency causes significant noise in forward rendering and gradient calculation, making optimization harder and yielding worse view synthesis and noisy geometry [S2].
*   **Gradient Disturbance:** Using pixel-level shading in the initial phase disturbs geometry gradient directions and causes convergence challenges [S1, unofficial].

## Subtopics

### Geometry-Material Decoupling Optimization
A relaxation technique that decouples the strong mutual dependency between geometry and material optimization to stabilize training [S2]. It applies an approximation during training and uses learnable compensation factors [S2]. Without this approximation, the baseline achieves PSNR 26.44, SSIM 0.9255, LPIPS 0.0681 on a 2000-image test set, whereas the decoupled method achieves PSNR 30.01, SSIM 0.9542, LPIPS 0.0430 [S2].

## Operating characteristics
*   **Performance:** The decoupled approach significantly boosts view synthesis quality and geometry reconstruction compared to the baseline without approximation [S2].
*   **Metrics:** On a 2000-image test set, the method achieves PSNR 30.01, SSIM 0.9542, LPIPS 0.0430 [S2].
*   **Strengths:** Stabilizes training when optimizing geometry and material simultaneously and reduces noise in geometry reconstruction [S2].
*   **Limitations:** Requires additional learnable compensation factors and careful management of the approximation for final rendering quality [S2].

## Background
The method builds on Reflective Gaussian Splatting, which enhances underlying geometry during optimization [S1, unofficial]. It addresses challenges in efficient relighting and geometry reconstruction using Gaussian Surfels [S2].

## Sources
[S1] Reflective Gaussian Splatting, https://doi.org/10.48550/arxiv.2412.19282, fetched 2026-10-26 (unofficial)
[S2] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
