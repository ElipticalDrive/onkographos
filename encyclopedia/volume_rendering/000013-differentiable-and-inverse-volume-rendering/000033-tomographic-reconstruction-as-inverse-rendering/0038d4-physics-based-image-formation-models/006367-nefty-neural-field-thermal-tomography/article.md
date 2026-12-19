# NeFTY (Neural Field Thermal Tomography)
Also called: Neural Field Thermal Tomography, Ours

## Overview
NeFTY is a hard-constrained neural field framework for label-free three-dimensional inverse heat conduction, recovering spatially varying thermal diffusivity fields from surface thermal observations [S1, unofficial]. It solves the ill-posed inverse problem by parameterizing the diffusivity as a continuous coordinate-based neural network and enforcing the heat equation as a hard constraint via a differentiable implicit-Euler solver with harmonic-mean interface flux, avoiding the gradient decoupling and saturation pathologies of soft-constrained Physics-Informed Neural Networks (PINNs) [S1, unofficial]. Unlike its siblings [Space-Time Image Formation Model](3268-space-time-image-formation-model.md) and [B-mode Image Reconstruction](5511-b-mode-image-reconstruction.md) which often rely on soft penalties or 1D pixel-wise inversions, NeFTY ensures the governing PDE holds exactly on the discretization, enabling non-vanishing gradients from surface data to the diffusivity network via the adjoint of the discrete heat operator [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A sequence of noisy surface temperature measurements $\hat{T}(\cdot, t_i)$ at observation window $\Gamma_{obs}$ and time steps $t_i$ for $i=1,\dots,M$ [S1, unofficial].
- **Output:** The parameters $\theta$ of a neural network representing the thermal diffusivity field $\alpha_\theta(\mathbf{x})$ [S1, unofficial].

**Data Structures:**
1.  **Neural Diffusivity Field:** A fully connected MLP $f_\theta$ with depth $L_{MLP}$, hidden width $W_{MLP}$, ReLU activations, and a single skip connection re-injecting encoded coordinates at the middle layer [S1, unofficial].
2.  **Grid:** A uniform Cartesian grid covering domain $\Omega$ with $N_x \times N_y \times N_z$ nodes, spacings $\Delta x, \Delta y, \Delta z$, and $N_t$ time steps of size $\Delta t$ [S1, unofficial].
3.  **State Variables:**
    -   $T_n \in \mathbb{R}^{N_g}$: Discrete temperature deviation from ambient at time step $n$.
    -   $\mu_n \in \mathbb{R}^{N_g}$: Adjoint variable at time step $n$.
    -   $\alpha_\theta(\mathbf{x})$: Diffusivity field sampled at grid nodes.

**Numbered Steps:**

1.  **Coordinate Encoding:** Normalize input coordinates $\mathbf{x} \in [-1, 1]^3$ [S1, unofficial]. Apply Fourier feature encoding $\gamma(\mathbf{x}) \in \mathbb{R}^{2DN}$:
    $$
    \gamma(\mathbf{x}) = [\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{N-1} \pi \mathbf{x}), \cos(2^{N-1} \pi \mathbf{x})]
    $$
    where $N$ is the bandwidth [S1, unofficial].

2.  **Frequency Annealing:** Apply a cosine schedule to suppress high-frequency noise amplification during early training [S1, unofficial]. Let $\beta$ linearly increase from $0$ to $N$ over $T_{FA}$ optimization steps [S1, unofficial]. The weight for the $k$-th band ($k=0,\dots,N-1$) is:
    $$
    w_k(\beta) = 0.5 \left( 1 - \cos\left( \pi \cdot \text{clamp}\left(\frac{\beta - k}{1}, 0, 1\right) \right) \right)
    $$
    Multiply the $k$-th band of $\gamma(\mathbf{x})$ by $w_k(\beta)$ [S1, unofficial].

3.  **Diffusivity Parameterization:** Compute the bounded diffusivity field:
    $$
    \alpha_\theta(\mathbf{x}) = \alpha_{min} + (\alpha_{max} - \alpha_{min}) \cdot \sigma(f_\theta(\gamma(\mathbf{x})))
    $$
    where $\sigma$ is the logistic sigmoid, and $\alpha_{min}, \alpha_{max} > 0$ are physical bounds calibrated to the bulk-to-defect contrast [S1, unofficial].

4.  **Forward Solver (Implicit Euler):**
    a. Construct the finite-volume diffusion operator $L(\alpha_\theta)$ [S1, unofficial]. For an interior node $(i,j,k)$, the operator acts as:
    $$
    [L(\alpha_\theta)T]_{i,j,k} = \frac{1}{\Delta x} \left[ \bar{\alpha}_{i+1/2,j,k}(T_{i+1,j,k} - T_{i,j,k}) - \bar{\alpha}_{i-1/2,j,k}(T_{i,j,k} - T_{i-1,j,k}) \right] + \text{y-terms} + \text{z-terms}
    $$
    where face-centered coefficients $\bar{\alpha}$ are the harmonic mean of neighboring cell-centered values:
    $$
    \bar{\alpha}_{i+1/2} = \frac{2 \alpha_i \alpha_{i+1}}{\alpha_i + \alpha_{i+1}}
    $$
    b. Apply boundary conditions:
    -   Lateral: Periodicity via circular padding (wrap $i=0$ to $N_x-1$).
    -   Through-thickness: Adiabatic (zero-flux) via replicate padding (zeroing cross-face increments) or Robin condition via ghost-cell update [S1, unofficial].
    c. Form the system matrix $A(\alpha_\theta) = I - \Delta t L(\alpha_\theta)$ [S1, unofficial].
    d. Solve $A(\alpha_\theta) T_{n+1} = T_n$ using $K$ unrolled Jacobi iterations:
    $$
    T^{(\kappa+1)} = D^{-1} (T_n - R T^{(\kappa)})
    $$
    where $A = D + R$, initialized from the previous frame's solution (warm-start). $K$ is chosen such that the residual falls below the camera noise floor (empirically $K=50$) [S1, unofficial].

5.  **Loss Computation:** Compute the discrete reconstruction objective:
    $$
    J_{disc}(\theta) = \sum_{i=1}^M \| \Pi_\Gamma T_{n_i}(\alpha_\theta) - \hat{T}_i \|^2 + \lambda R(\alpha_\theta)
    $$
    where $\Pi_\Gamma$ extracts surface samples, and $R(\alpha_\theta)$ is the discrete total variation regularizer:
    $$
    R(\alpha_\theta) = \sum \Delta x \Delta y \Delta z \sqrt{ \left(\frac{\delta_x \alpha}{\Delta x}\right)^2 + \left(\frac{\delta_y \alpha}{\Delta y}\right)^2 + \left(\frac{\delta_z \alpha}{\Delta z}\right)^2 + \epsilon_{TV} }
    $$
    using forward differences with lateral periodic wrap and vanishing through-thickness difference at the top slice [S1, unofficial].

6.  **Adjoint Gradient Computation:**
    a. Initialize $\mu_{N_t+1} = 0$.
    b. Backward sweep for $n = N_t, \dots, 1$:
    $$
    A(\alpha_\theta)^\top \mu_n = \mu_{n+1} + \frac{\partial \ell_n}{\partial T_n}
    $$
    where $\ell_n$ collects data-fidelity terms at measurement frames (nonzero only if $n \in \{n_1, \dots, n_M\}$) [S1, unofficial]. Solve this linear system using the same Jacobi inner loop as the forward pass [S1, unofficial].
    c. Assemble the gradient with respect to network weights $\theta$:
    $$
    \frac{d J_{disc}}{d \theta} = \sum_{n=1}^{N_t} \left( \mu_n^\top \frac{\partial (L(\alpha_\theta) T_n)}{\partial \alpha_\theta} \frac{\partial \alpha_\theta}{\partial \theta} + \frac{\partial (\lambda R)}{\partial \alpha_\theta} \frac{\partial \alpha_\theta}{\partial \theta} \right)
    $$
    where $\frac{\partial \alpha_\theta}{\partial \theta}$ is the standard MLP Jacobian [S1, unofficial].

7.  **Optimization Update:** Update $\theta$ using an optimizer (e.g., Adam) with the computed gradient [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, depth=5, width=128):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.depth = depth

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < self.depth - 1:
                x = torch.relu(x)
        return x

class NeFTY:
    def __init__(self, Nx, Ny, Nz, Nt, dt, alpha_min, alpha_max, N_bandwidth, K_jacobi, lambda_tv, epsilon_tv):
        self.Nx, self.Ny, self.Nz, self.Nt = Nx, Ny, Nz, Nt
        self.Ng = Nx * Ny * Nz
        self.dt = dt
        self.alpha_min, self.alpha_max = alpha_min, alpha_max
        self.N = N_bandwidth
        self.K = K_jacobi
        self.lambda_tv = lambda_tv
        self.epsilon_tv = epsilon_tv
        
        self.f_theta = MLP(depth=5, width=128)
        
        self.x = torch.linspace(-1, 1, Nx)
        self.y = torch.linspace(-1, 1, Ny)
        self.z = torch.linspace(-1, 1, Nz)
        self.X, self.Y, self.Z = torch.meshgrid(self.x, self.y, self.z, indexing='ij')
        self.coords = torch.stack([self.X, self.Y, self.Z], dim=-1).reshape(-1, 3)
        
        self.dx = 2.0 / (Nx - 1)
        self.dy = 2.0 / (Ny - 1)
        self.dz = 2.0 / (Nz - 1)
        
        # Surface indices (front face z=0)
        self.surface_indices = torch.arange(0, self.Nx * self.Ny)

    def fourier_encoding(self, x, step, T_FA):
        freqs = (2 ** torch.arange(self.N, device=x.device)).float() * torch.pi
        sin_enc = torch.sin(freqs.view(1, -1, 1) * x.unsqueeze(1))
        cos_enc = torch.cos(freqs.view(1, -1, 1) * x.unsqueeze(1))
        
        beta = (step / T_FA) * self.N
        k = torch.arange(self.N, device=x.device).float()
        weights = 0.5 * (1 - torch.cos(torch.pi * torch.clamp((beta - k) / 1.0, 0, 1)))
        weights = weights.view(1, -1, 1)
        
        return torch.cat([sin_enc * weights, cos_enc * weights], dim=-1).reshape(x.shape[0], -1)

    def compute_diffusivity(self, coords, step, T_FA):
        enc = self.fourier_encoding(coords, step, T_FA)
        out = self.f_theta(enc)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(out)

    def harmonic_mean(self, alpha, dim):
        a_plus = alpha.roll(-1, dims=dim)
        a_minus = alpha.roll(1, dims=dim)
        return 2.0 * a_plus * a_minus / (a_plus + a_minus + 1e-8)

    def solve_jacobi(self, alpha_faces_x, alpha_faces_y, alpha_faces_z, b, T_init, K):
        T = T_init
        g_x = alpha_faces_x / (self.dx**2)
        g_y = alpha_faces_y / (self.dy**2)
        g_z = alpha_faces_z / (self.dz**2)
        
        g_x_sum = g_x + g_x.roll(1, dims=0)
        g_y_sum = g_y + g_y.roll(1, dims=1)
        g_z_sum = g_z + g_z.roll(1, dims=2)
        D = 1.0 + self.dt * (g_x_sum + g_y_sum + g_z_sum)
        D_inv = 1.0 / D
        
        for _ in range(K):
            flux_x = g_x * (T.roll(-1, dims=0) - T) + g_x.roll(1, dims=0) * (T.roll(1, dims=0) - T)
            flux_y = g_y * (T.roll(-1, dims=1) - T) + g_y.roll(1, dims=1) * (T.roll(1, dims=1) - T)
            flux_z = g_z * (T.roll(-1, dims=2) - T) + g_z.roll(1, dims=2) * (T.roll(1, dims=2) - T)
            
            T = D_inv * (b.reshape(self.Nx, self.Ny, self.Nz) + self.dt * (flux_x + flux_y + flux_z))
        return T

    def compute_tv(self, alpha_grid):
        alpha = alpha_grid.reshape(self.Nx, self.Ny, self.Nz)
        dx = alpha.roll(-1, dims=0) - alpha
        dy = alpha.roll(-1, dims=1) - alpha
        dz = torch.diff(alpha, dim=2)
        dz = torch.cat([dz, torch.zeros_like(dz[:, :, :1])], dim=2)
        
        dx = dx / self.dx
        dy = dy / self.dy
        dz = dz / self.dz
        tv = torch.sqrt(dx**2 + dy**2 + dz**2 + self.epsilon_tv)
        return torch.sum(tv) * self.dx * self.dy * self.dz

    def train_step(self, T_meas, T0, step, T_FA, measurement_indices):
        alpha_grid = self.compute_diffusivity(self.coords, step, T_FA)
        alpha = alpha_grid.reshape(self.Nx, self.Ny, self.Nz)
        
        T_current = T0
        T_history = [T_current]
        for _ in range(1, self.Nt + 1):
            alpha_faces_x = self.harmonic_mean(alpha, 0)
            alpha_faces_y = self.harmonic_mean(alpha, 1)
            alpha_faces_z = self.harmonic_mean(alpha, 2)
            T_current = self.solve_jacobi(alpha_faces_x, alpha_faces_y, alpha_faces_z, T_current, T_current, self.K)
            T_history.append(T_current)
            
        loss_data = 0.0
        for i, t_idx in enumerate(measurement_indices):
            T_surf = T_history[t_idx].reshape(-1)[self.surface_indices]
            T_meas_i = T_meas[i]
            loss_data += torch.sum((T_surf - T_meas_i)**2)
            
        loss_tv = self.lambda_tv * self.compute_tv(alpha_grid)
        loss = loss_data + loss_tv
        
        # Adjoint gradient computation (conceptual; in practice uses custom autograd or manual sweep)
        loss.backward()
        return loss
```

**Parameters:**
-   $\alpha_{min}, \alpha_{max}$: Physical bounds for diffusivity, chosen to span bulk-to-defect contrast without inducing ill-conditioning [S1, unofficial].
-   $N$: Bandwidth of the Fourier feature map, controlling the highest frequency representable by the network [S1, unofficial].
-   $\lambda$: Weight for the total variation regularizer $R(\alpha_\theta)$ [S1, unofficial].
-   $K$: Number of Jacobi iterations, empirically $K=50$ suffices to fall below camera noise floor [S1, unofficial].
-   $T_{FA}$: Frequency-annealing horizon, number of optimization steps over which $\beta$ increases from $0$ to $N$ [S1, unofficial].
-   $\epsilon_{TV}$: Smoothing constant for the total-variation regularizer [S1, unofficial].
-   Network architecture: Depth 5, width 128, totaling 4.91 M parameters [S1, unofficial].
-   Optimizer: Adam with learning rate $10^{-3}$ [S1, unofficial].
-   Iterations: 22,000 iterations for training [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Gradient Decoupling:** Standard PINNs suffer from gradient pathology in stiff parabolic PDEs because the PDE residual is high and rugged, causing the optimizer to fit boundary measurements while the diffusivity network saturates at a near-trivial field [S1, unofficial]. NeFTY avoids this by using hard constraints and adjoints [S1, unofficial].
-   **High-Frequency Noise Amplification:** Raising positional encoding bandwidth $N$ exposes the network to algebraic noise amplification along high-eigenmode left singular vectors of the parameter-to-observation map [S1, unofficial]. Frequency annealing mitigates this [S1, unofficial].
-   **Sigmoid Saturation:** Early training optimizer probing extreme diffusivity values can yield zero gradients through sigmoid saturation or stiff numerical regimes [S1, unofficial]. Bounded output prevents this [S1, unofficial].
-   **Shallow Defect Failure:** When defects are shallow and close to the laser-illuminated front surface, surface-only data become weakly sensitive to backface diffusivity, causing spurious low-$\alpha$ artifacts along the back boundary [S1, unofficial].
-   **Arithmetic Mean:** Using arithmetic mean for face diffusivity allows spurious heat leakage across interfaces; harmonic mean is required for effective-flux continuity [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Training time is 9.6 minutes per specimen on NVIDIA RTX PRO 6000 (96 GB) [S1, unofficial]. The backward sweep is $\sim 7\times$ faster than PhiFlow’s implicit solver [S1, unofficial].
-   **Memory Complexity:** Peak GPU memory is 4.3 GB, dominated by unrolled Jacobi iterations of the forward solve [S1, unofficial]. The discrete adjoint method reduces peak GPU memory by three orders of magnitude compared to standard Autograd (from 18.63 GB to 21.9 MB) [S1, unofficial]. The backward sweep has constant memory in $N_t$ [S1, unofficial].
-   **Performance:** On synthetic homogeneous and layered settings, NeFTY reaches volumetric IoU of 0.45 and 0.37, while soft-constrained PINN variants and a voxel-grid baseline remain at or near zero [S1, unofficial]. On real PVC data, it achieves 2D segmentation IoU of 0.431 and 2.5D depth Abs Rel of 0.465 [S1, unofficial].
-   **Strengths:** Label-free, handles stiff parabolic PDEs without gradient decoupling, efficient memory usage via adjoint method, robust to high-contrast interfaces via harmonic mean [S1, unofficial].
-   **Limitations:** Per-specimen optimization at higher latency than supervised feedforward inversion, attenuated quantitative recovery inside very high-contrast voids, evaluation against projected 2D and 2.5D supervision because public NDT benchmarks do not yet provide 3D volumetric ground truth [S1, unofficial].

## Background
NeFTY was proposed by Tao Zhong, Yixun Hu, Dongzhe Zheng, Aditya Sood, and Christine Allen-Blanchette from Princeton University in 2026 [S1, unofficial]. It addresses the limitations of soft-constrained PINNs and classical thermography pipelines (TSR, PPT, VWC) which reduce to 1D pixel-wise inversions that ignore lateral diffusion and bias estimates for shallow or low-aspect-ratio defects [S1, unofficial]. The method builds on the principles of differentiable physics and adjoint optimization, specifically tailored for the inverse heat conduction problem [S1, unofficial].

## Sources
[S1] [2603.11045] Neural Field Thermal Tomography: A Differentiable Physics Framework for Non-Destructive Evaluation, https://arxiv.org/abs/2603.11045, fetched 2026-10-29 (unofficial)
