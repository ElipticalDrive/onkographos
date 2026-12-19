# Depth Priors and Initialization
## Overview
Depth Priors and Initialization methods address the under-constrained optimization problem of single-view or sparse-view NeRF reconstruction by providing explicit geometric constraints via depth maps [S1, 14220]. Unlike standard photometric losses that only constrain color appearance, these methods explicitly constrain the geometric location of surfaces, reducing artifacts such as "floaters" and accelerating convergence [S1, 14220]. They set themselves apart from sibling methods like [Geometric Baseline Regularization](7475-geometric-baseline-regularization.md) by using depth not merely as a regularization term, but as a foundational initialization or direct supervision signal for scene geometry [8679, 14220].

## Shared principles
All methods in this family operate within the differentiable volume rendering framework where gradients flow from the loss $\mathcal{L}$ back through the rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and depth $\hat{\mathbf{D}}(\mathbf{r})$ to the network parameters $\theta$ (density $\sigma$ and color $\mathbf{c}$) [G].

The rendering process computes expected color and depth along rays $r(t) = o + td$ using sample points $t_i$ with weights $w_i = T(t_i)\rho(t_i)$, where $\rho(t_i) = 1 - \exp(-\sigma(\mathbf{r}(t_i))(t_{i+1} - t_i))$ and $T(t_i) = \prod_{j=1}^{i-1} (1 - \rho(t_j))$ [G]. The rendering weights $w_i$ serve as the probability distribution of absorption along the ray, often denoted as $h(t) = T(t)\sigma(t)$, which is used in distributional geometric losses [G].

The rendered depth is typically the expected distance along the ray:
$$ \hat{D}(\mathbf{r}) = \sum_{i=1}^N w_i t_i $$
where $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$ are the rendering weights, $t_i$ are sample depths, and $T_i$ is the accumulated transmittance [G].

Gradients are backpropagated through the differentiable volume rendering process to update the density and color field parameters [G].

## Subtopics

### [Single-view NeRF Training with Depth Map](8679-single-view-nerf-training-with-depth-map.md)
This method addresses the under-constrained optimization problem of single-view NeRF reconstruction by initializing the geometry of visible regions using a 360-degree depth estimation [8679]. It sets itself apart from sibling methods like [Depth Supervision](14220-depth-supervision.md) by using depth maps not merely as a regularization term during training, but as a foundational initialization step for the scene geometry via deformable alignment of perspective projections [8679].

### [Depth Supervision](14220-depth-supervision.md)
Depth Supervision is a training technique that improves reconstructed geometry and reduces artifacts (such as "floaters") by providing depth priors via off-the-shelf depth estimation models or sparse ground-truth depth maps [14220]. It sets itself apart from standard photometric losses by explicitly constraining the geometric location of the surface, rather than its shape or color appearance [14220]. While effective in Gaussian Splatting contexts [14220] and few-shot NeRF settings [14220], its application using monocular priors in single-image reconstruction has shown mixed results, sometimes failing to improve quality or being harmful [14220].

### Depth Supervision with Planar Architectural Depth Priors
This variant incorporates precomputed depth estimates for floor, ceiling, and walls into NeRF training to enforce geometric constraints on textureless planar surfaces [S1]. The process involves computing depth estimates for these architectural elements using semantic segmentation, then incorporating these priors into training with MSE and BoundL losses alongside photometric loss [S1]. The BoundL tolerance $\delta$ is set to 1 mm [S1]. Loss weights are $\lambda_{color}=10, \lambda_{depth}=10$ for a bedroom scene and $\lambda_{color}=1, \lambda_{depth}=1$ for a living room scene [S1]. The RMSE of these priors against ground truth was 2.786 mm (bedroom) and 3.201 mm (living room) [S1]. This approach converged in 120,000 iterations, which is faster than photometric-only (200k) and patch-regularization (280k) methods, because depth supervision enables quick identification of empty spaces and concentrates sampling on occupied regions [S1].

## Background
The application of planar architectural depth priors for indoor scenes was detailed in recent work on improving geometric consistency for 360-degree NeRFs [S1]. Monocular depth estimators can introduce noise, and their application in single-image reconstruction has shown mixed results, sometimes failing to improve quality or being harmful [14220]. When depth maps are estimated or come from different scales, they must be refitted against a prior point cloud to ensure consistent scaling across frames [14220].

## Sources
[S1] Improving Geometric Consistency for 360-Degree Neural Radiance Fields in Indoor Scenarios, https://arxiv.org/abs/2503.13710v1, fetched 2026-10-27
