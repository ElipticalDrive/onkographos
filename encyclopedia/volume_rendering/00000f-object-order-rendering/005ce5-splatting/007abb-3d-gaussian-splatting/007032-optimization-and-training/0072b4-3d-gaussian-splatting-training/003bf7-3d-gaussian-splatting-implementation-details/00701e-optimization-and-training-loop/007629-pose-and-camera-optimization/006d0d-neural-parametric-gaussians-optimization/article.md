# Neural Parametric Gaussians Optimization

Also called: two-stage optimization for monocular non-rigid reconstruction

## Overview
Neural Parametric Gaussians (NPGs) is a two-stage optimization method for monocular non-rigid object reconstruction that combines a coarse parametric point model regularized by a low-rank deformation basis with 3D Gaussians to model fine geometric and appearance details efficiently [S1]. Unlike single-stage differentiable splatting approaches, it explicitly decouples coarse template estimation from fine detail fitting to maintain geometric consistency across timesteps [S1].

## How it works
The method optimizes a representation consisting of a coarse parametric point cloud and a set of 3D Gaussians attached to these points [S1]. The optimization proceeds in two distinct stages, followed by an optional finetuning phase [S1].

### Inputs and Outputs
**Inputs:**
*   A sequence of monocular images $\{I_t\}_{t=1}^T$ corresponding to timesteps $t$ [S1].
*   Optional masks for dynamic objects if static background elements are present [S1].

**Outputs:**
*   A coarse parametric point model: a set of $N_p$ points $\{P_i\}_{i=1}^{N_p}$ and a low-rank deformation basis [S1].
*   A set of 3D Gaussians $\{G_j\}$ with positions, scales, rotations, opacities, and spherical harmonics coefficients, attached to the deforming points [S1].

### Data Structures
1.  **Coarse Parametric Model:**
    *   **Points:** $N_p$ points in 3D space. The source uses $N_p = 1500$ [S1].
    *   **Deformation Basis:** A low-rank basis of size $K$ [S1]. The coefficients for this basis are computed by a 6-layer Multi-Layer Perceptron (MLP) [S1].
    *   **MLP:** Takes timestep or latent codes as input and outputs the deformation basis coefficients [S1].
2.  **3D Gaussians:**
    *   **Position:** Derived from the deformed coarse points.
    *   **Scale:** Optimizable parameters $\sigma$.
    *   **Rotation:** Optimizable parameters (quaternions).
    *   **Opacity:** Optimizable parameters.
    *   **Appearance:** Spherical Harmonics coefficients.
    *   **Interpolation Weights:** Parameters $w$ that blend the coarse geometry with the Gaussian details [S1].

### Numbered Steps

**Stage 1: Coarse Parametric Point Model Optimization** [S1]
1.  Initialize $N_p$ points (e.g., 1500) to represent the coarse object geometry [S1].
2.  Define a 6-layer MLP to compute coefficients for the low-rank deformation basis of size $K$ [S1].
3.  Optimize the point positions, MLP weights, and basis coefficients to minimize the photometric loss between rendered images and target images [S1].
4.  Apply a **rigidity loss** during this stage to keep the template consistent across timesteps [S1].
5.  Use the Adam optimizer with a batch size of 10, a learning rate of 0.0005 with cosine annealing and warm-up, trained for 100,000 iterations [S1].

**Stage 2: 3D Gaussian Refinement**
1.  Initialize 3D Gaussians attached to the optimized coarse points from Stage 1 [S1].
2.  Optimize Gaussian scale and interpolation weights $w$ [S1]. Other Gaussian attributes (rotation, opacity, appearance) are optimized using standard 3DGS procedures [G].
3.  Adopt the learning rate schedule from 3D Gaussian Splatting (3DGS) [S1].
    *   The learning rate for interpolation weights $w$ matches the default point position learning rate in 3DGS [S1].
    *   The Gaussian scale learning rate is adapted to 0.0005 [S1].
4.  Train for a total of 70,000 iterations [S1].
5.  Use an exponential learning rate scheduler for Gaussian scales, starting high and decaying to 0.0005 [S1].

**Optional Finetuning**
1.  Continue optimizing Stage 1 parameters (coarse points and MLP) alongside Stage 2 parameters [S1].
2.  Use a learning rate of 0.0001 for Stage 1 parameters during this phase [S1].

### Formulas
The total loss $\mathcal{L}$ combines a photometric reconstruction error and a rigidity loss $\mathcal{L}_{\text{rigid}}$ [S1]. The exact photometric loss formulation is not given in the sources [S1].

### Parameters
*   **Deformation Basis Size ($K$):** Controls regularization strength [S1]. A smaller $K$ over-regularizes (restricts non-rigid deformations), while a larger $K$ overfits (hinders novel view synthesis) [S1]. The optimal value found for the synthetic cactus sequence is 25 [S1].
*   **Number of Coarse Points ($N_p$):** 1500 [S1].
*   **MLP Depth:** 6 layers [S1].
*   **Stage 1 Iterations:** 100,000 [S1].
*   **Stage 2 Iterations:** 70,000 [S1].
*   **Stage 1 Learning Rate:** 0.0005 with cosine annealing and warm-up [S1].
*   **Stage 2 Scale Learning Rate:** 0.0005 [S1].
*   **Finetuning Learning Rate:** 0.0001 [S1].

### Edge Cases and Pitfalls
*   **Template Collapse:** If the camera is very static, the optimized template may collapse to a flat surface, leading to incorrect deformation [S1]. This is a critical failure mode for monocular non-rigid reconstruction [S1].
*   **Static Background:** In object-centric settings with large static ground planes, masks for dynamic objects only may be required to obtain valid results [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DeformationMLP(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=6):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        self.net = nn.Sequential(*layers)
    def forward(self, t): return self.net(t)

def npgs_optimization(images, num_timesteps):
    # Stage 1: Coarse Parametric Point Model Optimization
    N_p = 1500
    K = 25
    coarse_points = torch.randn(N_p, 3) * 0.1
    basis = nn.Parameter(torch.randn(K, 3))
    mlp = DeformationMLP()
    optimizer1 = torch.optim.Adam([coarse_points, mlp.parameters()], lr=0.0005)
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingWarmupRestarts(optimizer1, T_max=100000)

    for step in range(100000):
        t_batch = torch.randint(0, num_timesteps, (10,))
        coeffs = mlp(t_batch)  # Shape: (10, K)
        deformed_points = coarse_points + coeffs @ basis  # Shape: (10, N_p, 3)
        # [G] Differentiable projection and accumulation of coarse points
        # [G] Compute photometric loss between rendered and target images
        # [G] Compute rigidity loss to keep template consistent across timesteps
        loss = torch.tensor(0.0)
        optimizer1.zero_grad(); loss.backward(); optimizer1.step(); scheduler1.step()

    # Stage 2: 3D Gaussian Refinement
    gaussians = {
        'positions': coarse_points.clone(),
        'scales': torch.ones(N_p, 3) * 0.01,
        'weights': torch.ones(N_p) * 0.5,
        'rotations': torch.zeros(N_p, 4),
        'opacities': torch.ones(N_p)
    }
    # LR for weights matches default 3DGS point position LR; scale LR adapted to 0.0005
    optimizer2 = torch.optim.Adam([gaussians['weights'], gaussians['scales']], lr=[0.00016, 0.0005])
    scheduler2 = torch.optim.lr_scheduler.ExponentialLR(optimizer2, gamma=0.999)

    for step in range(70000):
        t_batch = torch.randint(0, num_timesteps, (10,))
        coeffs = mlp(t_batch)
        gaussians['positions'] = coarse_points + coeffs @ basis
        # [G] Differentiable projection and accumulation of 3D Gaussians
        # [G] Compute photometric loss between rendered and target images
        loss = torch.tensor(0.0)
        optimizer2.zero_grad(); loss.backward(); optimizer2.step(); scheduler2.step()

    # Optional Finetuning: Continue optimizing Stage 1 parameters alongside Stage 2 parameters
    optimizer_ft = torch.optim.Adam([coarse_points, mlp.parameters(), gaussians['weights'], gaussians['scales']], lr=0.0001)
    for step in range(10000):
        t_batch = torch.randint(0, num_timesteps, (10,))
        coeffs = mlp(t_batch)
        gaussians['positions'] = coarse_points + coeffs @ basis
        # [G] Differentiable projection and accumulation of 3D Gaussians
        # [G] Compute photometric loss between rendered and target images
        loss = torch.tensor(0.0)
        optimizer_ft.zero_grad(); loss.backward(); optimizer_ft.step()

    return gaussians, coarse_points
```

## Operating characteristics
*   **Performance:** NPGs outperform Nerfies, HyperNeRF, TiNeuVox, and HexPlane on the Unbiased4D dataset, achieving a PSNR of 22.348 compared to 15.92-18.56 for baselines [S1].
*   **Strengths:** Successfully keeps coarse geometry intact over the sequence and fits high-frequency details, whereas baselines often fail to capture geometry correctly [S1].
*   **Limitations:** Highly ill-posed problem; performance depends on camera movement, lighting, speed, and extent of deformations [S1]. Fails if the camera is very static, leading to template collapse [S1].
*   **Complexity:** The method involves optimizing two distinct sets of parameters (coarse points/MLP and Gaussians) sequentially, which may increase training time compared to single-stage methods, but ensures geometric stability [S1].

## Background
Neural Parametric Gaussians (NPGs) was introduced in the paper "Neural Parametric Gaussians for Monocular Non-Rigid Object Reconstruction" [S1]. It addresses the challenge of reconstructing non-rigid objects from monocular videos, a problem that is highly ill-posed due to the lack of multi-view cues [S1]. The method builds on the principles of 3D Gaussian Splatting [S1] and integrates a parametric deformation model to regularize the reconstruction.

## Sources
[S1] Neural Parametric Gaussians for Monocular Non-Rigid Object Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01019, fetched 2026-10-26
