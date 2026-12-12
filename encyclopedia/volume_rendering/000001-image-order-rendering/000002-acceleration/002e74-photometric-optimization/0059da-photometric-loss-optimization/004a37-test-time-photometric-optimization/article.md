# Test-Time Photometric Optimization

Also called: Evaluation pose optimization, Gradient-driven camera pose refinement at test time, Test-time pose alignment via photometric error

## Overview
Test-Time Photometric Optimization is a post-processing step applied to trained Neural Radiance Field (NeRF) models to factor out camera pose errors from view synthesis quality metrics [S1, S2]. It solves the problem where inaccurate or drifting camera poses contaminate the evaluation of novel-view rendering quality [S2]. Unlike standard training which jointly optimizes scene and pose parameters, this method keeps the trained NeRF model fixed and performs gradient-driven camera pose alignment to minimize photometric error on synthesized images [S1]. It builds on [Photometric Loss Optimization](16507-photometric-loss-optimization.md) by restricting optimization to the camera pose parameters while holding the scene representation constant [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - A trained NeRF model with fixed parameters [S1].
  - A set of test rays $R$ corresponding to the target test views [S1].
  - Ground-truth target images $\hat{C}(r)$ for the test views [S1].
  - Initial estimated camera poses $v_{init}$ for the test views [S1].
- **Outputs:**
  - Optimized camera poses $v_{opt}$ [S1].
  - Rendered images $I(r; v_{opt})$ [S1].

**Data Structures:**
- Camera pose $v$: The optimization variable representing the camera transformation [S1].
- Rays $R$: Defined by origin $o$ and direction $d$ for each pixel [G].
- Scene parameters: Frozen during optimization [S1].

**Steps:**
1. **Initialization:** Start with the initial estimated test poses $v_{init}$ [S1].
2. **Ray Generation:** For each test view, generate rays $R$ from the camera origin defined by $v$ through each pixel [G].
3. **Rendering:** Render the image $I(r; v)$ for all rays $r \in R$ using the fixed NeRF model [S1].
4. **Loss Computation:** Compute the photometric loss $\mathcal{L}_{photo}$ between the rendered image $I$ and the target image $\hat{C}$ [S1]. The sources specify using the RGB loss ($L_{rgb}$) only [S2].
   $$
   \mathcal{L}_{photo} = \frac{1}{|R|} \sum_{r \in R} \| I(r) - \hat{C}(r) \|^2
   $$
5. **Gradient Computation:** Compute the gradient of the loss with respect to the camera pose parameters $v$ [S1].
   $$
   \nabla_v \mathcal{L}_{photo}
   $$
6. **Pose Update:** Update the camera pose $v$ using gradient descent [S1].
   $$
   v_{t+1} = v_t - \eta \nabla_v \mathcal{L}_{photo}
   $$
   where $\eta$ is the learning rate [G].
7. **Iteration:** Repeat steps 3–6 for a fixed number of iterations or until convergence [S1].
8. **Transformation:** Transform the test views to the coordinate system of the optimized poses by applying the scale, rotation, and translation from the alignment analysis [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def test_time_photometric_optimization(fixed_model, rays, targets, initial_poses, optimizer, max_iters):
    """
    Optimizes camera poses at test time to minimize photometric error.
    
    Args:
        fixed_model: Trained NeRF model with frozen parameters.
        rays: Tensor of ray origins and directions for test views.
        targets: Tensor of ground-truth pixel colors for test views.
        initial_poses: Initial estimated camera poses.
        optimizer: Gradient descent optimizer for camera poses.
        max_iters: Number of optimization steps.
        
    Returns:
        Optimized camera poses.
    """
    # Initialize poses as differentiable parameters
    poses = initial_poses.clone()
    poses.requires_grad = True
    
    for _ in range(max_iters):
        # Render current poses with fixed model
        rendered = fixed_model(rays, poses)
        
        # Compute RGB photometric loss (L2)
        loss = torch.mean((rendered - targets) ** 2)
        
        # Backpropagate gradients through the renderer
        loss.backward()
        
        # Update camera poses
        optimizer.step()
        optimizer.zero_grad()
        
    return poses
```

**Parameters:**
- Learning rate $\eta$: Not given in the sources. [G]
- Max iterations: Not given in the sources. [G]
- Loss function: RGB loss ($L_{rgb}$) only [S2].

**Edge Cases and Pitfalls:**
- Pose errors introduced by drifting geometry can contaminate view synthesis quality measurement if not compensated [S2].
- The method is used to factor out pose error from view synthesis quality, so it should be applied consistently for fairness when comparing methods with fixed noisy poses (e.g., from COLMAP) [S1].

## Subtopics

### [Inverse Manipulation (Inversion)](16780-inverse-manipulation-inversion.md)
Inverse Manipulation is an iterative optimization method that inversely projects an input image onto the generation manifold of a trained scene generator by optimizing shape code, appearance code, and camera pose. It differs from sibling methods by searching for a new optimal code via gradient descent using an Expectation-Maximization strategy rather than assuming known generation conditions or interpolating between existing latent codes. Choose it when applying text-driven or attribute-based manipulation to arbitrary input images requires recovering the latent representation that generated the input.

### [Learnable Point Light Optimization](23281-learnable-point-light-optimization.md)
Learnable Point Light Optimization is a test-time photometric optimization method that adjusts the 3D position and intensity of a point light source to match a target rendered image using only image-space supervision. It differs from sibling methods like Inverse Manipulation by focusing specifically on optimizing the geometric properties and intensity of a single point light source rather than inverting complex material or lighting distributions. Choose it when refining lighting parameters for a specific scene under image-space supervision.

## Operating characteristics
- **Time Complexity:** Rendering a 1920 × 1080 image takes ∼ 16.4 seconds [S2]. The training speed is 30K rays per second [S2].
- **Memory Complexity:** Not given in the sources. [G]
- **Scaling:** The computational cost scales linearly with the number of test views and the pixel resolution [G].
- **Strengths:** Factors out pose error from view synthesis quality, providing a fairer evaluation of novel-view rendering performance [S1]. Compensates for pose errors introduced by drifting geometry [S2].
- **Limitations:** Requires ground-truth target images for the test views [S1].
- **When to use:** When evaluating novel-view synthesis quality in the presence of inaccurate or drifting camera poses [S1, S2].
- **When not to use:** Not given in the sources. [G]

## Background
Test-Time Photometric Optimization was introduced in the context of evaluating Neural Radiance Fields from sparse and noisy poses [S1]. It builds on previous works that use similar techniques to factor out pose error from view synthesis quality [S1]. The method is particularly relevant for datasets where pose positions are not in metric space, such that translation error has no units [S1]. It is used in experiments where poses are refined and also in experiments with fixed initial noisy poses for fairness [S1].

## Sources
[S1] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
[S2] Multi-Level Neural Scene Graphs for Dynamic Urban Environments, https://doi.org/10.1109/cvpr52733.2024.01996, fetched 2026-10-29
