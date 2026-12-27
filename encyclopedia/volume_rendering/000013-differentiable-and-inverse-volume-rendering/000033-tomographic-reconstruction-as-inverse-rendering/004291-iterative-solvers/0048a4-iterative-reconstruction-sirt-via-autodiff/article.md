# Iterative Reconstruction (SIRT via Autodiff)
Also called: Gradient Descent Reconstruction
## Overview
This method performs tomographic reconstruction by treating the volume as a differentiable parameter tensor and minimizing the mean squared error between simulated projections and measured data using automatic differentiation [S1, unofficial]. It differs from traditional algebraic solvers like [SIRT (Simultaneous Iterative Reconstruction Technique)](3101-sirt-simultaneous-iterative-reconstruction-technique.md) by replacing explicit matrix-vector multiplication with a differentiable forward projector, allowing the use of standard optimizers (e.g., Adam) and integration with deep learning components [S1, unofficial].
## How it works
**Inputs:**
- Measured projections: Tensor of shape $(N, H, W)$, where $N=180$ and $H=W=256$ per the source geometry setup [S1, unofficial].
- Projection angles: Array of $N$ angles in radians (typically 180 evenly spaced values) [S1, unofficial].
- Volume shape: Tuple $(D, D, D)$ [S1, unofficial].
- Hyperparameters: Learning rate $\eta$ (default $10^{-2}$), number of iterations $I$ (default 50) [S1, unofficial].

**Outputs:**
- Reconstructed volume: Tensor of shape $(D, D, D)$ representing the density field [S1, unofficial].

**Data Structures:**
- The volume is stored as a PyTorch tensor with `requires_grad=True` to enable gradient computation [S1, unofficial].
- The optimizer maintains internal state for momentum and variance estimates (Adam) [G].

**Steps:**
1. **Initialization:** Create a volume tensor $V \in \mathbb{R}^{D \times D \times D}$ with `requires_grad=True` [S1, unofficial].
2. **Optimizer Setup:** Initialize an Adam optimizer with $V$ as the parameter and learning rate $\eta = 10^{-2}$ [S1, unofficial].
3. **Iteration Loop:** For $i$ from 1 to $I$:
    a. **Zero Gradients:** Clear gradients of $V$ [S1, unofficial].
    b. **Forward Projection:** Compute simulated projections $P_{sim}$ by applying the differentiable forward projector $\mathcal{F}$ to $V$:
       $$ P_{sim} = \mathcal{F}(V, \{\theta_j\}_{j=1}^N) $$
       The projector $\mathcal{F}$ typically uses ray casting or a cone-beam geometry model [S1, unofficial].
    c. **Loss Computation:** Calculate the Mean Squared Error (MSE) between simulated projections $P_{sim}$ and measured projections $P_{meas}$:
       $$ L = \frac{1}{N \cdot H \cdot W} \sum_{j=1}^{N} \sum_{y=1}^{H} \sum_{z=1}^{W} (P_{sim}[j, y, z] - P_{meas}[j, y, z])^2 $$
    d. **Backpropagation:** Compute gradients $\nabla_V L$ by calling `loss.backward()` [S1, unofficial].
    e. **Update:** Step the optimizer to update $V$ [S1, unofficial].
4. **Post-processing:** Optionally normalize the volume or apply a deep learning denoiser [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def iterative_reconstruction_autodiff(projections, angles, vol_shape, lr=1e-2, iters=50):
    # Initialize volume tensor with gradient tracking
    volume = torch.zeros(vol_shape, requires_grad=True, device=projections.device)
    
    # Initialize Adam optimizer
    optimizer = torch.optim.Adam([volume], lr=lr)
    
    def forward_project(vol, angs):
        # Differentiable forward projector: ray casting with trilinear interpolation [G]
        num_angles = len(angs)
        D, H, W = vol.shape
        simulated = torch.zeros((num_angles, H, W), device=vol.device)
        
        for i, angle in enumerate(angs):
            # Generate detector grid coordinates normalized to [-1, 1] [G]
            y = torch.linspace(-1, 1, H, device=vol.device)
            x = torch.linspace(-1, 1, W, device=vol.device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            
            # Rotate coordinates to match projection angle [G]
            c, s = torch.cos(angle), torch.sin(angle)
            rx = grid_x * c - grid_y * s
            ry = grid_x * s + grid_y * c
            
            # Create 3D grid for volume sampling [G]
            z = torch.linspace(-1, 1, D, device=vol.device)
            grid_z = z.view(D, 1, 1).expand(D, H, W).permute(1, 2, 0)
            grid_3d = torch.stack([rx, ry, grid_z], dim=-1)
            
            # Sample volume tensor using trilinear interpolation [G]
            vol_4d = vol.unsqueeze(0)
            proj = F.grid_sample(vol_4d, grid_3d.unsqueeze(0), align_corners=True).squeeze()
            simulated[i] = proj
        return simulated

    for _ in range(iters):
        optimizer.zero_grad()
        simulated = forward_project(volume, angles)
        loss = F.mse_loss(simulated, projections)
        loss.backward()
        optimizer.step()
    return volume.detach()
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision in ray marching and interpolation can cause artifacts; double precision or gradient clipping may be needed [G].
- **Boundaries:** Rays exiting the volume bounds must be handled to avoid out-of-bounds tensor access during sampling [G].
- **Local Minima:** The non-convex nature of the loss landscape can trap optimization in local minima [G].
- **Compute Cost:** Each iteration requires a full forward projection, which is computationally expensive [S2, unofficial].

## Subtopics

### [ACID (Adversarial Calibration Iterative Deep learning)](16417-acid-adversarial-calibration-iterative-deep-learning.md)
ACID is an iterative reconstruction framework that stabilizes an unstable deep reconstruction neural network by combining it with a Compressed Sensing (CS)-based sparsity-promoting module. It minimizes an objective function balancing neural network output consistency, data fidelity, residual error energy, and sparsity. ACID searches for a solution good in three aspects: image sparsity, big-data-driven prior, and iterative calibration to eliminate unexplained residual data. It differs from standard sparsity-minimization reconstruction by incorporating a data-driven deep prior ($\Phi$) to fill gaps where sparsity alone may not yield a unique solution, especially when the measurement matrix does not satisfy the Restricted Isometry Property (RIP). Unlike traditional iterative reconstruction which searches for a feasible solution within the space of sparse solutions, ACID simultaneously optimizes for sparsity, data-driven priors, and residual calibration.

### [Implicit Neural Representation (INR) for Tomography](19578-implicit-neural-representation-inr-for-tomography.md)
This method reconstructs 3D volumes from 2D projection images by representing the volume density as a continuous Implicit Neural Network (INR) rather than a discrete voxel grid. It solves the tomographic reconstruction problem by optimizing the network parameters to minimize the difference between simulated projections and measured data, while simultaneously optimizing the 3D pose (orientation) for each projection. Unlike discrete voxel-based methods such as [Iterative Reconstruction (SIRT via Autodiff)](12326-iterative-reconstruction-sirt-via-autodiff.md), the INR approach enables arbitrarily fine sampling and projection at any orientation without interpolation, making it particularly robust to missing wedges, large tilt steps, and low electron fluence noise.

### Model-based Iterative Reconstruction
A variant of IR that models the system (focal spot, detector response) in addition to statistical noise [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Can produce high-quality reconstruction under noise, sparse views, and physics constraints [S1, unofficial].
- **Strengths:** Flexible integration with deep learning components [S1, unofficial].
- **Limitations:** Computationally expensive, as each iteration requires a full forward projection [S2, unofficial].
- **When to Use:** When high-quality reconstruction is needed under challenging conditions [S1, unofficial].
- **When Not to Use:** Not given in the sources. [G]

## Background
This method leverages automatic differentiation in deep learning frameworks like PyTorch to perform gradient-based optimization for tomographic reconstruction [S1, unofficial].

## Sources
[S1] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
[S2] 3D reconstruction from CT, https://pycad.co/blog/3-d-reconstruction-ct/, fetched 2026-10-26 (unofficial)
