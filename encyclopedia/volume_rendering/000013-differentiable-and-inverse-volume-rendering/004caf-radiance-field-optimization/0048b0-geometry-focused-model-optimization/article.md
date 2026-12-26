# Geometry Focused Model Optimization
## Overview
Geometry Focused Model Optimization stabilizes the joint optimization of scene geometry and material properties in differentiable volume rendering [S1, unofficial][S2]. It addresses the strong mutual dependency and gradient noise that arise when optimizing complex shading models alongside geometric primitives by decoupling their optimization phases and applying a simplified initial shading stage [S1, unofficial][S2].

## How it works
**Inputs:** Set of Gaussian primitives $\mathcal{G}$ with geometry parameters $\theta_g$ and material parameters $\theta_m$, camera poses, target images, and a fixed light direction [S1, unofficial][S2].
**Outputs:** Optimized primitives $\mathcal{G}^*$ with stable geometry and accurate materials [S1, unofficial][S2].
**Data Structures:** Each primitive stores geometry parameters (position, covariance/rotation, normal) and material parameters (albedo, roughness, metallic, opacity) [S1, unofficial][S2].

**Steps:**
1. **Initial Stage (Per-Gaussian Shading):** Apply the rendering equation directly to each Gaussian primitive to compute outgoing radiance using its material and geometry properties, then alpha-blend during rasterization [S1, unofficial]. This stabilizes gradient transfer to geometry in the initial phase [S1, unofficial].
2. **Decoupled Optimization:** Apply an approximation to decouple geometry and material optimization [S2]. Use learnable compensation factors during training and testing [S2].
3. **Baseline Evaluation:** Remove the approximation and compensation factors only for baseline comparison [S2].

**Formulas:**
Rendering with alpha blending: $C = \sum_{i \in \mathcal{N}} T_i \alpha_i L_i$, where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance, $\mathcal{N}$ is the set of depth-sorted primitives, $\alpha_i$ is opacity, and $L_i$ is outgoing radiance [G].

**Parameters:**
- Initial stage duration: Not given in the sources.
- Compensation factors: Learnable scalars applied per primitive or globally [S2].

**Edge Cases and Pitfalls:**
- Without the approximation, strong dependency and noise in forward rendering and gradient calculation make optimization significantly harder, yielding worse view synthesis and noisy geometry [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_focused_optimization(primitives, cameras, targets, total_steps, initial_steps, lr, light_dir):
    # Initialize learnable compensation factors for geometry and material
    gamma_g = [1.0 for _ in primitives]
    gamma_m = [1.0 for _ in primitives]
    
    for step in range(total_steps):
        phase = "initial" if step < initial_steps else "full"
        
        for cam, target in zip(cameras, targets):
            # Zero gradients
            for p in primitives: p.grad = 0.0
            for g in gamma_g: g.grad = 0.0
            for m in gamma_m: m.grad = 0.0
            
            # Render current frame
            rendered = render(primitives, gamma_g, gamma_m, phase, cam, light_dir)
            
            # Compute loss
            loss = sum((r - t) ** 2 for r, t in zip(rendered, target)) / len(rendered)
            
            # Backpropagation step (framework dependent)
            # loss.backward()
            
            # Parameter update
            for p in primitives: p.param -= lr * p.grad
            for g in gamma_g: g -= lr * g.grad
            for m in gamma_m: m -= lr * m.grad
            
    return primitives, gamma_g, gamma_m

def render(primitives, gamma_g, gamma_m, phase, cam, light_dir):
    # Sort primitives by depth for correct alpha blending
    sorted_prims = sorted(primitives, key=lambda p: p.depth)
    image = [0.0] * (cam.width * cam.height)
    T = 1.0
    for i, prim in enumerate(sorted_prims):
        if phase == "initial":
            # Direct shading per Gaussian using local material and geometry [S1, unofficial]
            L = dot(prim.albedo, max(dot(prim.normal, light_dir), 0.0))
        else:
            # Full PBR shading evaluation is not specified in the sources [G]
            L = gamma_g[i] * gamma_m[i] * dot(prim.albedo, max(dot(prim.normal, light_dir), 0.0))
        
        # Alpha blending accumulation
        pixel_idx = i % (cam.width * cam.height)
        image[pixel_idx] += T * prim.alpha * L
        T *= (1.0 - prim.alpha)
    return image
```

## Subtopics

### Geometry-Material Decoupling Optimization
A relaxation technique that decouples the strong mutual dependency between geometry and material optimization to stabilize training [S2]. It applies an approximation to decouple the optimization, uses learnable compensation factors during training and testing, and removes the approximation and compensation factors only for baseline comparison [S2]. Without this approximation, strong dependency and noise in forward rendering and gradient calculation make optimization significantly harder, yielding worse view synthesis and noisy geometry [S2]. On a 2000-image test set, the baseline without approximation achieves PSNR 26.44, SSIM 0.9255, LPIPS 0.0681, while the decoupled method achieves PSNR 30.01, SSIM 0.9542, LPIPS 0.0430 [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On the Stanford-ORB dataset, the method achieves the best PSNR and chamfer distance metrics across baselines [S2]. On the RenderCapture dataset "Cup" scene (2000-image test set), it achieves PSNR 30.01, SSIM 0.9542, LPIPS 0.0430 [S2].
- **Strengths:** Stabilizes gradient transfer to geometry; significantly improves view synthesis quality and geometry reconstruction compared to coupled optimization [S1, unofficial][S2].
- **Limitations:** SSIM and LPIPS metrics are on par with or slightly worse than some baselines (e.g., GaussianShader) as they are less sensitive to shading errors [S2].
- **When to Use:** When optimizing complex material models alongside geometry in Gaussian splatting or similar volumetric representations [S1, unofficial][S2].
- **When Not to Use:** Not given in the sources.

## Background
Proposed in Reflective Gaussian Splatting [S1, unofficial] and Differentiable Light Transport with Gaussian Surfels [S2]. The initial stage with per-Gaussian shading was introduced to address convergence challenges where pixel-level shading disturbs gradient directions of the geometry [S1, unofficial]. The geometry-material decoupling approximation was introduced to handle the strong dependency and noise when optimizing both geometry and material simultaneously [S2].

## Sources
[S1] Reflective Gaussian Splatting, https://doi.org/10.48550/arxiv.2412.19282, fetched 2026-10-26 (unofficial)
[S2] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27
