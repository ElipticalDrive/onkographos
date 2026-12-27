# Hyperparameter Schedule
Also called: Multi-stage Velocity/Density Optimization Schedule, Velocity and Density Synchronization Schedule

## Overview
This method defines a temporal progression for optimizing radiance field parameters by separating the optimization of velocity and density fields into distinct phases to manage memory and convergence stability [S1]. It sets itself apart from sibling methods like [SAMURAI Optimization Schedule](18655-samurai-optimization-schedule.md) by explicitly synchronizing density and velocity updates in a coupled phase after an initial pre-optimization of velocity, rather than using simulated annealing or static stage splits [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A sequence of volume rendering parameters including density fields $\rho_t, \rho_{t+1}$ and velocity fields for the first frame [S1].
- **Outputs:** Optimized density and velocity parameters [S1].

**Data Structures:**
- **Density Field:** Represented as $\rho_t$ and $\rho_{t+1}$ [S1].
- **Velocity Field:** Optimized for the first frame [S1].
- **Resolution Mismatch Handling:** The velocity optimization operates on a lower resolution than the density fields [S1]. Densities are temporarily down-sampled using filtering to match the velocity resolution during this phase [S1].

**Steps:**
1. **Pre-optimization Phase:** Optimize the velocity of the first frame [S1]. Scale the optimization process 4 times through specific iteration counts: $14 \rightarrow 18 \rightarrow 21 \rightarrow 25 \rightarrow 30$ [S1]. During this phase, density fields $\rho_t$ and $\rho_{t+1}$ are down-sampled (with filtering) to match the lower resolution of the velocity field [S1].
2. **Coupled Phase:** Synchronize the optimization of density and velocity [S1]. Scale the optimization process an additional 8 times through specific iteration counts: $30 \rightarrow 36 \rightarrow 43 \rightarrow 51 \rightarrow 62 \rightarrow 74 \rightarrow 88 \rightarrow 106 \rightarrow 128$ [S1]. Densities are used at their native resolution in this phase [S1].

**Parameters:**
- **Iteration Scales:** The specific iteration counts listed above define the duration of each sub-stage [S1].
- **Regularization:** No smoothness regularization is used for density or velocity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hyperparameter_schedule_optimization(velocity, density_t, density_t_plus_1, 
                                         pre_opt_iters, coupled_iters, target_image):
    """
    Implements the Hyperparameter Schedule for velocity and density optimization.
    
    Args:
        velocity: Initial velocity field for the first frame.
        density_t: Density field at time t.
        density_t_plus_1: Density field at time t+1.
        pre_opt_iters: List of iteration counts for pre-optimization [14, 18, 21, 25, 30].
        coupled_iters: List of iteration counts for coupled phase [36, 43, 51, 62, 74, 88, 106, 128].
        target_image: Reference image for loss computation.
        
    Returns:
        Optimized velocity, density_t, density_t_plus_1.
    """
    # Pre-optimization Phase: Velocity only, lower resolution
    for iters in pre_opt_iters:
        # Down-sample densities to match velocity resolution using filtering [S1]
        scale = velocity.resolution / density_t.resolution
        density_t_down = torch.nn.functional.interpolate(density_t, scale_factor=scale, mode='bilinear', align_corners=False)
        density_t_plus_1_down = torch.nn.functional.interpolate(density_t_plus_1, scale_factor=scale, mode='bilinear', align_corners=False)
        
        for step in range(iters):
            # Forward pass: Render using velocity and down-sampled densities
            # Rendering forward pass not specified in sources [G]
            rendered_image = torch.zeros_like(target_image)
            
            # Compute loss (mean squared error)
            loss = torch.mean((rendered_image - target_image) ** 2)
            
            # Backpropagate and update velocity
            loss.backward()
            optimizer.step()
            
    # Coupled Phase: Density and Velocity synchronized, native resolution
    for iters in coupled_iters:
        for step in range(iters):
            # Forward pass: Render using velocity and native-resolution densities
            # Rendering forward pass not specified in sources [G]
            rendered_image = torch.zeros_like(target_image)
            
            # Compute loss
            loss = torch.mean((rendered_image - target_image) ** 2)
            
            # Backpropagate and update both velocity and densities
            loss.backward()
            optimizer.step()
            
    return velocity, density_t, density_t_plus_1
```

**Edge Cases and Pitfalls:**
- **Resolution Mismatch:** Failure to properly down-sample densities with filtering in the pre-optimization phase may lead to inconsistent gradients [S1].
- **Memory Usage:** Naive automatic differentiation of long sequences requires significant memory; this schedule mitigates this by breaking the optimization into smaller, manageable stages [S1].

## Subtopics

### Two-Stage Optimization with Simulated Annealing Perturbation
This variant uses a two-stage approach where Stage 1 optimizes position parameters (x, y, width, height, rotation) and Stage 2 optimizes position and rotation [S2, unofficial]. In Stage 2, simulated annealing is applied: if the iteration count is a multiple of 10 and the temperature is greater than 0.01, a random perturbation is added to the rotation parameter [S2, unofficial]. The temperature is updated by multiplying it by a cooling rate (0.98) after each perturbation step [S2, unofficial]. The rotation angle is normalized to the range $[-\pi, \pi]$ using `torch.remainder` after each optimizer step [S2, unofficial]. The best result from multiple runs is selected based on the lowest final loss [S2, unofficial]. Initial temperature is 0.1 [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The method divides the optimization into multiple stages with increasing iteration counts, potentially increasing total training time compared to a single-stage optimization, but improving convergence stability [S1].
- **Memory Complexity:** By breaking the optimization into stages and using lower resolutions for velocity in the pre-optimization phase, it reduces memory requirements compared to full-sequence backpropagation [S1].
- **Strengths:** Effective for fluid reconstruction where velocity and density fields have different optimal resolutions and scales [S1]. The synchronized coupled phase ensures consistency between the two fields [S1].
- **Limitations:** Requires careful tuning of iteration counts for each stage [S1].
- **When to Use:** Suitable for differentiable volume rendering of dynamic scenes (e.g., fluid) where velocity and density fields need to be optimized jointly but benefit from separate initial tuning [S1].

## Background
This method originates from research on global transport for fluid reconstruction with learned self-supervision [S1]. It addresses the challenge of optimizing velocity and density fields in differentiable volume rendering by separating the optimization into pre-optimization and coupled phases [S1].

## Sources
[S1] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S2] Pytorchを使った微分可能なレンダリング(2D:四角形) - Zenn, https://zenn.dev/navigation_surg/articles/d7eba3bdc2d183, fetched 2026-10-30 (unofficial)
