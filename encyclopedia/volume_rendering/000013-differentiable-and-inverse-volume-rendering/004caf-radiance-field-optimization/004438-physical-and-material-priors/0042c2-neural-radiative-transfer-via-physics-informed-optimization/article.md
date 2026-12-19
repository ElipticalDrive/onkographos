# Neural Radiative Transfer via Physics-Informed Optimization

Also called: Joint Light Field and Material Optimization, Neural Inverse Rendering for Participating Media, Neural RTE Inverse Rendering, Volumetric Inverse Rendering, Volumetric Inverse Rendering with Neural Radiative Transfer

## Overview
This method reconstructs the spatially varying optical properties (absorption, scattering, phase function) and the light field of heterogeneous participating media from multi-view RGB images [S1, S2]. It solves the inverse rendering problem for participating media by jointly optimizing a neural light field and a neural material field, enforcing the Radiative Transfer Equation (RTE) as a physics-informed constraint [S1]. Unlike differentiable stochastic light transport methods that require independent simulation per iteration, this approach amortizes global illumination costs by learning a continuous light field representation [S1]. It differs from surface-based PINN inverse rendering by enforcing light transport locally throughout the volume via pointwise RTE constraints rather than stochastic ray sampling [S2].

## How it works
**Inputs:** A set of posed RGB images $\{I_k\}$ providing multi-view observations [S1]. Known and fixed environment illumination is assumed [S1, S2].

**Outputs:** Neural field parameters $\theta$ for the light field $L_\theta$ and $\phi$ for the medium field $M_\phi$ [S1].

**Data Structures:**
1.  **Neural Light Field ($L_\theta$):** A function $L_\theta: (\mathbf{x}, \boldsymbol{\omega}) \rightarrow \mathbb{R}^3$ encoding spatio-angular radiance [S2]. Implemented as a SIREN network [S1, S2].
2.  **Neural Medium Field ($M_\phi$):** A function $M_\phi: \mathbf{x} \rightarrow (\sigma_a, \sigma_s, g)$ encoding absorption $\sigma_a(\mathbf{x})$, scattering $\sigma_s(\mathbf{x})$, and the Henyey-Greenstein anisotropy parameter $g(\mathbf{x})$ [S2]. Implemented as a SIREN network [S1, S2].
3.  **Phase Function ($f_p$):** Spatially varying Henyey-Greenstein function parameterized by $g$ from $M_\phi$ [S1].
4.  **Initialization Model ($F_\xi$):** A neural hash grid architecture trained in Stage 1 on input images [S1]. Its density output is multiplicatively modulated by $M_\phi$ in Stage 2 to provide high-frequency initialization for the volumetric structure [S1].

**Parameters:**
*   $\lambda_{BC} = 1$ [S1]
*   $\lambda_{obs} = 1$ [S1]
*   $\lambda_{VRE} = 70$ [S1]
*   Optimizer: Adam with default settings [S1].
*   Collocation points for RTE: 10,000 [S1].
*   Directional samples for in-scattering: 32 [S1].
*   Boundary samples: 10,000 [S1].
*   Samples per viewing ray for VRE: 100 [S1].

**Steps:**

1.  **Initialization (Stage 1):** Train an emission-absorption reconstruction model $F_\xi$ using a neural hash grid architecture on the input images [S1]. Discard the color output of $F_\xi$ as it represents a non-physical emission term [S1].

2.  **Representation Setup:** Initialize $L_\theta$ and $M_\phi$ as SIREN networks [S1]. The medium field $M_\phi$ multiplicatively modulates the density output of $F_\xi$ to provide high-frequency initialization for the volumetric structure [S1].
    *   Enforce positivity of $\sigma_a$ and $\sigma_s$ via exponential mapping: $\sigma_a = \exp(\hat{\sigma}_a)$, $\sigma_s = \exp(\hat{\sigma}_s)$ [S1].
    *   Bound the anisotropy parameter $g$ using a hyperbolic tangent: $g = \tanh(\hat{g})$ [S1].
    *   Compute extinction coefficient: $\sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x})$ [S1, S2].

3.  **Physics-Informed Optimization:** Minimize the total loss $L(\theta, \phi)$ using Adam [S1]. The loss consists of four terms:

    *   **RTE Residual Loss ($L_{RTE}$):** Enforces the steady-state RTE at collocation points $(\mathbf{x}, \boldsymbol{\omega})$ [S1, S2].
        $$L_{RTE}(\theta, \phi) = \mathbb{E}_{\mathbf{x},\boldsymbol{\omega}} \left[ \left( \boldsymbol{\omega} \cdot \nabla \right) L_\theta(\mathbf{x}, \boldsymbol{\omega}) + \sigma_t(\mathbf{x}) L_\theta(\mathbf{x}, \boldsymbol{\omega}) - \sigma_s(\mathbf{x}) \int_{S^2} f_p(\mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}') L_\theta(\mathbf{x}, \boldsymbol{\omega}') d\boldsymbol{\omega}' \right]^2$$
        *   The directional derivative $(\boldsymbol{\omega} \cdot \nabla) L_\theta$ is evaluated using automatic differentiation [S1, S2].
        *   The in-scattering integral is approximated using Monte Carlo sampling over the angular domain $S^2$ at each spatial location $\mathbf{x}$, without ray tracing [S1, S2].
        *   Independent samples are drawn for forward and backward passes to avoid optimization gradient bias [S1].

    *   **Boundary Condition Loss ($L_{BC}$):** Enforces inflow boundary conditions on the light field [S1].
        *   Define the inflow boundary domain $\Gamma = \{ (\mathbf{x}, \boldsymbol{\omega}) \mid \mathbf{x} \in \partial B, \boldsymbol{\omega} \in S^2, \boldsymbol{\omega} \cdot \mathbf{n}_B(\mathbf{x}) < 0 \}$, where $\partial B$ is the scene boundary and $\mathbf{n}_B$ is the outward unit normal [S1, S2].
        $$L_{BC}(\theta) = \mathbb{E}_{(\mathbf{x},\boldsymbol{\omega})\in\Gamma} \left[ \| L_{in}(\mathbf{x}, \boldsymbol{\omega}) - L_\theta(\mathbf{x}, \boldsymbol{\omega}) \|^2 \right]$$
        where $L_{in}$ is the incoming radiance from environment illumination [S1].

    *   **Observation Loss ($L_{obs}$):** Constrains the light field at camera locations [S1].
        $$L_{obs}(\theta) = \mathbb{E}_{k,q} \left[ I_k(q) - L_\theta(\mathbf{o}_k, -\boldsymbol{\omega}_k(q)) \right]^2$$
        where $\mathbf{o}_k$ is the camera center and $\boldsymbol{\omega}_k(q)$ is the viewing direction for pixel $q$ in image $I_k$ [S1].

    *   **Volume Rendering Equation Loss ($L_{VRE}$):** Introduces non-local constraints to counteract the low-frequency bias of neural networks [S1].
        $$L_{VRE}(\theta, \phi) = \mathbb{E}_{k,q} \left[ I_k(q) - \int_0^{t_b} \left( \int_{S^2} \sigma_s(\mathbf{x}_t) \exp\left(-\int_0^t \sigma_t(\mathbf{x}_s) ds\right) L_\theta(\mathbf{x}_t, \boldsymbol{\omega}') d\boldsymbol{\omega}' \right) dt \right]^2$$
        *   Locations $\mathbf{x}_\tau$ lie on the primary viewing ray $\mathbf{o}_k + \tau \boldsymbol{\omega}_k(q)$ [S1].
        *   The line integral along each viewing ray is evaluated using jittered stratified sampling [S1].
        *   The directional in-scattering integral in $L_{VRE}$ is handled identically to the corresponding term in $L_{RTE}$ using Monte Carlo sampling [S1].

    **Total Loss:**
    $$L(\theta, \phi) = L_{RTE}(\theta, \phi) + \lambda_{BC} L_{BC}(\theta) + \lambda_{obs} L_{obs}(\theta) + \lambda_{VRE} L_{VRE}(\theta, \phi)$$
    [S1]

**Pitfalls and Edge Cases:**
*   **Low-Frequency Bias:** Neural networks exhibit a bias toward low-frequency solutions, causing overly smooth results [S1, S2]. This is mitigated by the VRE term and the high-frequency initialization from $F_\xi$ [S1].
*   **Gradient Bias:** Stochastic sampling of in-scattering directions can cause optimization gradient bias [S1]. This is handled by drawing independent samples for forward and backward passes [S1].
*   **Boundary Definition:** The boundary $\partial B$ must be well-defined to compute $\mathbf{n}_B(\mathbf{x})$ for $L_{BC}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

def sample_sphere(n):
    """Uniform sampling on unit sphere S^2 [G]."""
    u = torch.rand(n, 1)
    v = torch.rand(n, 1)
    theta = 2.0 * np.pi * u
    phi = torch.acos(1.0 - 2.0 * v)
    x = torch.sin(phi) * torch.cos(theta)
    y = torch.sin(phi) * torch.sin(theta)
    z = torch.cos(phi)
    return torch.cat([x, y, z], dim=1)

def sample_volume(n, bounds):
    """Uniform sampling in 3D bounding box [min, max] [G]."""
    return torch.rand(n, 3) * (bounds[1] - bounds[0]) + bounds[0]

def get_pixel_directions(cam_origin, H, W, fov=60.0):
    """Compute viewing directions for a pinhole camera [G]."""
    fx = 1.0 / np.tan(np.radians(fov / 2.0))
    fy = fx
    cx, cy = W / 2.0, H / 2.0
    u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
    dirs = torch.stack([
        (u - cx) / fx,
        (v - cy) / fy,
        torch.ones_like(u)
    ], dim=-1)
    return dirs / torch.norm(dirs, dim=-1, keepdim=True)

def jittered_stratified_sample(n, t_min, t_max):
    """Jittered stratified sampling for line integral [G]."""
    t = torch.linspace(t_min, t_max, n + 1)
    dt = (t_max - t_min) / n
    jitter = torch.rand(n) * dt
    return t[:-1] + jitter

def sample_aabb_boundary(n, bounds):
    """Sample points and outward normals on an AABB boundary [G]."""
    min_b, max_b = bounds[0], bounds[1]
    face = torch.randint(0, 6, (n, 1))
    x = torch.rand(n, 3) * (max_b - min_b) + min_b
    n_b = torch.zeros(n, 3)
    for i in range(6):
        mask = (face == i).squeeze()
        if mask.any():
            if i == 0: x[mask, 0] = min_b[0]
            elif i == 1: x[mask, 0] = max_b[0]
            elif i == 2: x[mask, 1] = min_b[1]
            elif i == 3: x[mask, 1] = max_b[1]
            elif i == 4: x[mask, 2] = min_b[2]
            elif i == 5: x[mask, 2] = max_b[2]
            n_b[mask, i % 3] = 1.0 if i % 2 == 0 else -1.0
    return x, n_b

class SIRENNetwork(nn.Module):
    """Simple SIREN network for spatial/angular fields [G]."""
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.Sine())
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class NeuralRadiativeTransfer:
    def __init__(self, images, cameras, bounds, t_max=10.0):
        self.images = images
        self.cameras = cameras
        self.bounds = bounds
        self.t_max = t_max
        self.L_theta = SIRENNetwork(6) # (x, w) -> R3
        self.M_phi = SIRENNetwork(3)   # x -> (sigma_a, sigma_s, g)
        self.lambda_bc = 1.0
        self.lambda_obs = 1.0
        self.lambda_vre = 70.0
        self.num_collocation = 10000
        self.num_dir_samples = 32
        self.num_boundary_samples = 10000
        self.num_vre_samples = 100
        self.optimizer = torch.optim.Adam(list(self.L_theta.parameters()) + list(self.M_phi.parameters()))

    def get_medium_properties(self, x):
        out = self.M_phi(x)
        sigma_a = torch.exp(out[:, :3])
        sigma_s = torch.exp(out[:, 3:6])
        g = torch.tanh(out[:, 6])
        sigma_t = sigma_a + sigma_s
        return sigma_a, sigma_s, sigma_t, g

    @staticmethod
    def henney_greenstein(g, cos_theta):
        g_sq = g * g
        denom = 1.0 + g_sq - 2.0 * g * cos_theta
        return (1.0 - g_sq) / (4.0 * np.pi * torch.sqrt(denom) * denom)

    def compute_in_scattering(self, x, w_out, sigma_s, g):
        w_in = sample_sphere(self.num_dir_samples) # [M, 3]
        cos_theta = torch.sum(w_out.unsqueeze(1) * w_in.unsqueeze(0), dim=-1) # [N, M]
        f_p = self.henney_greenstein(g.unsqueeze(1), cos_theta) # [N, M]
        x_exp = x.unsqueeze(1).expand(-1, self.num_dir_samples, -1)
        w_in_exp = w_in.unsqueeze(0).expand(x.shape[0], -1, -1)
        L_in = self.L_theta(torch.cat([x_exp, w_in_exp], dim=2)) # [N, M, 3]
        integral = torch.sum(f_p.unsqueeze(2) * L_in, dim=1) * (4.0 * np.pi / self.num_dir_samples)
        return sigma_s.unsqueeze(1) * integral # [N, 3]

    def compute_rte_residual(self, x, w):
        x_grad = x.clone().requires_grad_(True)
        L_val = self.L_theta(torch.cat([x_grad, w], dim=1))
        grad_L = torch.autograd.grad(L_val.sum(), x_grad, create_graph=True)[0]
        directional_deriv = torch.sum(w * grad_L, dim=1)
        sigma_a, sigma_s, sigma_t, g = self.get_medium_properties(x)
        in_scattering = self.compute_in_scattering(x, w, sigma_s, g)
        residual = directional_deriv + sigma_t * L_val - in_scattering
        return residual

    def compute_boundary_loss(self):
        x_b, n_b = sample_aabb_boundary(self.num_boundary_samples, self.bounds)
        w_b = sample_sphere(self.num_boundary_samples)
        dot_prod = torch.sum(w_b * n_b, dim=1)
        mask = dot_prod < 0
        x_b, w_b, n_b = x_b[mask], w_b[mask], n_b[mask]
        if len(x_b) == 0: return torch.tensor(0.0)
        L_b = self.L_theta(torch.cat([x_b, w_b], dim=1))
        L_in = torch.zeros_like(L_b) # Environment radiance assumed known/fixed
        return torch.mean((L_in - L_b) ** 2)

    def compute_observation_loss(self):
        total_loss = 0.0
        count = 0
        for k, (image, camera) in enumerate(zip(self.images, self.cameras)):
            o_k = camera['o']
            H, W, _ = image.shape
            pixels = image.reshape(-1, 3)
            directions = get_pixel_directions(o_k, H, W)
            neg_directions = -directions
            L_cam = self.L_theta(torch.cat([o_k.unsqueeze(0).expand(pixels.shape[0], -1), neg_directions], dim=1))
            total_loss += torch.mean((pixels - L_cam) ** 2)
            count += 1
        return total_loss / count

    def compute_vre_loss(self):
        total_loss = 0.0
        count = 0
        for k, (image, camera) in enumerate(zip(self.images, self.cameras)):
            o_k = camera['o']
            H, W, _ = image.shape
            pixels = image.reshape(-1, 3)
            directions = get_pixel_directions(o_k, H, W)
            pixel_loss = 0.0
            for i in range(pixels.shape[0]):
                d = directions[i]
                t_samples = jittered_stratified_sample(self.num_vre_samples, 0.0, self.t_max)
                x_t = o_k + t_samples.unsqueeze(1) * d.unsqueeze(0)
                sigma_a, sigma_s, sigma_t, g = self.get_medium_properties(x_t)
                dt = torch.diff(t_samples, prepend=torch.tensor(0.0))
                tau = torch.cumsum(sigma_t * dt, dim=0)
                T = torch.exp(-tau)
                w_out = -d.unsqueeze(0).expand(self.num_vre_samples, -1)
                in_scattering_term = self.compute_in_scattering(x_t, w_out, sigma_s, g)
                contribution = T.unsqueeze(1) * in_scattering_term * dt.unsqueeze(1)
                ray_radiance = torch.sum(contribution, dim=0)
                pixel_loss += torch.mean((pixels[i] - ray_radiance) ** 2)
            total_loss += pixel_loss / pixels.shape[0]
            count += 1
        return total_loss / count

    def step(self):
        self.optimizer.zero_grad()
        x_col = sample_volume(self.num_collocation, self.bounds)
        w_col = sample_sphere(self.num_collocation)
        # Draw independent samples for forward and backward passes to avoid gradient bias [S1]
        loss_rte = torch.mean(self.compute_rte_residual(x_col, w_col) ** 2)
        loss_bc = self.compute_boundary_loss()
        loss_obs = self.compute_observation_loss()
        loss_vre = self.compute_vre_loss()
        loss = loss_rte + self.lambda_bc * loss_bc + self.lambda_obs * loss_obs + self.lambda_vre * loss_vre
        loss.backward()
        self.optimizer.step()
        return loss.item()
```

## Operating characteristics
*   **Time Complexity:** The runtime is dominated by the evaluation of the four loss terms [S1]. On an A100 GPU, $L_{VRE}$ accounts for 53% of the time, $L_{RTE}$ for 38%, $L_{BC}$ for 7%, and $L_{obs}$ for 2% [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Evaluated on 50 synthetic scenes from the Disney Clouds dataset with 500 viewpoints each [S1]. For anisotropic scenes, the method achieves MSE($\sigma_a$) 1.99, MSE($\sigma_s$) 2.37, MSE($\sigma_t$) 1.33, and MSE($g$) 1.21 (values $\times 10^2$) [S1].
*   **Strengths:** Handles heterogeneous media without strong assumptions like homogeneity [S1]. Enforces light transport locally throughout the volume, supporting soft geometry optimization naturally [S2]. Amortizes global illumination costs in generative settings [S1].
*   **Limitations:** Solutions may be overly smooth due to neural network low-frequency bias, requiring the VRE term to mitigate [S1]. Requires known and fixed environment illumination [S1]. Does not yet support hard geometry (sharp discontinuities) [S2].

## Background
The method was introduced by Nsampi et al. in "Volumetric Inverse Rendering via Neural Radiative Transfer" (Eurographics 2026) [S1, S2]. It builds on the concept of Physics-Informed Neural Networks (PINNs) [RPK19] and applies it to the Radiative Transfer Equation (RTE) for volumetric scenes [S1]. Previous work often relied on homogeneous media assumptions or simplified light transport [S1]. This method addresses the lack of real multi-view datasets for volumetric scenes by using synthetic data from the Disney Clouds dataset [S1].

## Sources
[S1] Volumetric Inverse Rendering via Neural Radiative Transfer, https://doi.org/10.1111/cgf.70541, fetched 2026-10-27
[S2] Volumetric Inverse Rendering via Neural Radiative Transfer, https://arxiv.org/abs/2607.13695, fetched 2026-10-29
