# Deformable Neural Radiance Fields (Nerfies)

Also called: Deformable NeRF (Nerfies), Nerfies, Nerfies: Deformable Neural Radiance Fields

## Overview
Deformable Neural Radiance Fields (Nerfies) is a method for reconstructing non-rigidly deforming scenes from monocular video by decomposing the scene into a static canonical template volume and a learned continuous deformation field [S2]. It solves the problem of free-viewpoint synthesis for dynamic subjects (e.g., selfies) by mapping observation-space points to a canonical space using a deformation field conditioned on per-frame latent codes [S1, unofficial][S2]. Unlike sibling methods that condition deformation on time or use mesh/voxel grids, Nerfies uses a continuous MLP deformation field conditioned on a per-example latent code, enabling hard geometric correspondences that do not drift [S2]. It is distinguished by its use of elastic regularization to resolve ambiguities between motion and scaling, and a coarse-to-fine optimization scheme to avoid local minima [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of $n$ images $\{I_i\}_{i=1}^n$ captured from varying viewpoints of a non-rigidly deforming scene.
*   **Outputs:** A canonical radiance field $F$ (geometry and appearance) and a deformation field $T$ (observation-to-canonical mapping), allowing novel view synthesis for any frame $i$ and camera pose.

**Data Structures:**
1.  **Canonical NeRF ($F$):** A coordinate-based MLP mapping $(x, d) \to (\sigma, c)$, where $x \in \mathbb{R}^3$ is position, $d \in \mathbb{R}^3$ is viewing direction, $\sigma$ is density, and $c$ is color. [S2]
2.  **Deformation Field ($T$):** An MLP mapping $(x, \omega_i) \to x'$, where $x \in \mathbb{R}^3$ is observation-space coordinate, $\omega_i \in \mathbb{R}^8$ is the per-frame latent deformation code, and $x' \in \mathbb{R}^3$ is the canonical-space coordinate. [S2]
    *   **Architecture:** Depth 6, hidden size 128, skip connection at the 4th layer. [S2]
    *   **Parameterization:** The output of the MLP is a screw axis $S = (r, v) \in \mathbb{R}^6$, representing an SE(3) transformation. [S2]
3.  **Latent Codes:**
    *   $\omega_i$: Per-frame learned latent deformation code (dimension 8). [S2]
    *   $\psi_i$: Per-frame learned latent appearance code (dimension 8), modulating color output to handle exposure/white balance variations. [S2]
4.  **Positional Encoding:** Input coordinates $x$ are encoded using $\gamma_\alpha(x)$, which applies frequency-dependent weights $w_j(\alpha)$ to sine/cosine basis functions. [S2]

**Formulas:**
1.  **Observation-Space Radiance Field:**
    $$G(x, d, \psi_i, \omega_i) = F(T(x, \omega_i), d, \psi_i)$$
    Where $G$ is the radiance field evaluated in the observation frame, $F$ is the canonical NeRF, $T$ is the deformation mapping, $x$ is the observation coordinate, $d$ is the viewing direction, $\psi_i$ is the appearance code, and $\omega_i$ is the deformation code. [S2]

2.  **SE(3) Transformation (Deformation):**
    The deformation field $W$ outputs $(r, v)$. The rotation matrix $e^r \in SO(3)$ is computed via Rodrigues' formula:
    $$e^r = I + \frac{\sin \theta}{\theta}[r]_\times + \frac{1 - \cos \theta}{\theta^2}[r]_\times^2$$
    where $\hat{r} = r/\|r\|$ is the axis, $\theta = \|r\|$ is the angle, and $[r]_\times$ is the cross-product matrix. [S2]
    The translation $p$ is recovered from the screw motion:
    $$p = Gv, \quad G = I + \frac{1 - \cos \theta}{\theta^2}[r]_\times + \frac{\theta - \sin \theta}{\theta^3}[r]_\times^2$$
    The transformed canonical point is:
    $$x' = e^S x = e^r x + p$$
    [S2]

3.  **Elastic Regularization Loss:**
    To prevent distortion, the method penalizes the deviation of the deformation Jacobian $J_T(x)$ from a rigid rotation. Using the log of singular values $\Sigma$ of $J_T(x)$:
    $$L_{\text{elastic}}(x) = \|\log \Sigma - \log I\|_F = \|\log \Sigma\|_F$$
    A robust version uses the Geman-McClure error function $\rho$ with hyperparameter $c=0.03$:
    $$L_{\text{elastic-r}}(x) = \rho(\|\log \Sigma\|_F, c), \quad \rho(x, c) = \frac{2(x/c)^2}{(x/c)^2 + 4}$$
    [S2]

4.  **Background Regularization Loss:**
    For known static 3D points $\{x_k\}_{k=1}^K$ (e.g., from SfM):
    $$L_{\text{bg}} = \frac{1}{K} \sum_{k=1}^K \|T(x_k) - x_k\|^2$$
    [S2]

5.  **Coarse-to-Fine Positional Encoding:**
    The weight for frequency band $j$ is:
    $$w_j(\alpha) = \frac{1 - \cos(\pi \cdot \text{clamp}(\alpha - j, 0, 1))}{2}$$
    The encoding is $\gamma_\alpha(x) = (x, \dots, w_k(\alpha)\sin(2^k \pi x), w_k(\alpha)\cos(2^k \pi x), \dots)$. [S2]

**Parameters:**
*   $\omega_i, \psi_i$: Dimension 8. [S2]
*   $c$: Geman-McClure hyperparameter, 0.03. [S2]
*   $\lambda, \mu$: Loss weighting for elastic and background regularization, $10^{-3}$. [S2]
*   $m$: Max frequency bands, 6. [S2]
*   $N$: Total iterations for annealing, 80,000. [S2]
*   Ray samples: 256 coarse and 256 fine samples per ray. [S2]

**Numbered Steps:**
1.  **Initialization:** Initialize the last layer weights of the deformation MLP from $U(-10^{-5}, 10^{-5})$ to ensure the deformation starts near the identity ($e^S = I$ when $S=0$). [S2]
2.  **Latent Code Optimization:** Initialize per-frame latent deformation codes $\omega_i$ and appearance codes $\psi_i$ as trainable embeddings. [S2]
3.  **Ray Casting:** For each training image $i$, cast rays from the camera pose. Sample points $x$ along the rays in observation space. [S2]
4.  **Deformation Mapping:** For each sample $x$, query the deformation field $T(x, \omega_i)$ to obtain the canonical coordinate $x'$. [S2]
5.  **Radiance Query:** Query the canonical NeRF $F$ with $(x', d, \psi_i)$ to obtain density $\sigma$ and color $c$. [S2]
6.  **Volume Rendering:** Integrate $\sigma$ and $c$ along the ray to compute the rendered pixel color, following the standard NeRF volume rendering equation. [S2]
7.  **Regularization (Elastic):** Compute the Jacobian $J_T(x)$ of the deformation field at each sample point using automatic differentiation. Compute $L_{\text{elastic-r}}(x)$. Weight this loss by the sample's contribution $w_i$ to the rendered view (from NeRF Eqn. 5) to allow free deformation in empty space. [S2]
8.  **Regularization (Background):** If static 3D points are available, compute $L_{\text{bg}}$. [S2]
9.  **Optimization:** Minimize the total loss $L_{\text{total}} = L_{\text{rgb}} + \lambda L_{\text{elastic-r}} + \mu L_{\text{bg}}$ using Adam optimizer. [S2]
10. **Coarse-to-Fine Annealing:** During training, linearly anneal $\alpha(t) = m \cdot (t/N)$ from 0 to $m$ over $N$ iterations. This slides a truncated Hann window across the frequency bands of the positional encoding, starting with low frequencies and gradually introducing high frequencies. [S2]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.autograd as autograd

class DeformableNeRF:
    def __init__(self, canonical_nerf, deformation_mlp, num_frames, latent_dim=8):
        self.canonical_nerf = canonical_nerf
        self.deformation_mlp = deformation_mlp
        self.num_frames = num_frames
        self.latent_dim = latent_dim
        
        # Initialize latent codes
        self.omega = nn.Embedding(num_frames, latent_dim) # Deformation codes
        self.psi = nn.Embedding(num_frames, latent_dim)   # Appearance codes
        
        # Initialize deformation MLP last layer near identity
        # Assuming deformation_mlp outputs 6 values (r, v)
        with torch.no_grad():
            self.deformation_mlp[-1].weight.uniform_(-1e-5, 1e-5)
            self.deformation_mlp[-1].bias.uniform_(-1e-5, 1e-5)

    def positional_encoding(self, x, alpha, num_bands=6):
        """
        Apply coarse-to-fine positional encoding.
        x: (..., 3)
        alpha: scalar annealing parameter [0, m]
        """
        # Standard NeRF PE generates sin/cos terms for frequencies 2^k
        # Here we modulate the amplitude of each frequency band j by w_j(alpha)
        # w_j(alpha) = (1 - cos(pi * clamp(alpha - j, 0, 1))) / 2
        
        # Simplified implementation assuming standard PE structure
        # In practice, this modifies the input to the MLP or the PE function itself
        # For the sake of self-contained pseudocode, we assume a helper that
        # returns the weighted PE vector.
        
        # Note: The exact PE generation is complex; this represents the weighting logic.
        # We assume `standard_pe(x)` returns the full vector of sin/cos terms.
        # We then apply the Hann window weights.
        
        # This is a conceptual representation of the weighting mechanism described in [S2]
        # Actual implementation requires constructing the PE matrix and applying weights.
        pass 

    def compute_se3_transform(self, r, v):
        """
        Compute SE(3) transformation from screw axis parameters (r, v).
        r: (..., 3) rotation vector
        v: (..., 3) translation vector component
        Returns: transformation matrix or function to apply to points
        """
        theta = torch.norm(r, dim=-1, keepdim=True)
        r_hat = r / (theta + 1e-8)
        
        # Rodrigues' formula for rotation matrix
        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        
        # Cross-product matrix [r_hat]_x
        # [x]_x y = x x y
        # Implementing cross product matrix manually for clarity
        def cross_product_matrix(v):
            x, y, z = v[..., 0:1], v[..., 1:2], v[..., 2:3]
            return torch.stack([
                torch.zeros_like(x), -z, y,
                z, torch.zeros_like(x), -x,
                -y, x, torch.zeros_like(x)
            ], dim=-1).view(*v.shape[:-1], 3, 3)

        r_hat_x = cross_product_matrix(r_hat)
        
        # R = I + sin(theta)[r_hat]_x + (1-cos(theta))[r_hat]_x^2
        I = torch.eye(3).to(r.device).unsqueeze(0).expand(*r.shape[:-1], 3, 3)
        R = I + (sin_theta / (theta + 1e-8)) * r_hat_x + \
            ((1 - cos_theta) / (theta + 1e-8)**2) * torch.bmm(r_hat_x, r_hat_x)
            
        # Translation p = Gv
        # G = I + ((1-cos)/theta^2)[r_hat]_x + ((theta-sin)/theta^3)[r_hat]_x^2
        G = I + ((1 - cos_theta) / (theta + 1e-8)**2) * r_hat_x + \
            ((theta - sin_theta) / (theta + 1e-8)**3) * torch.bmm(r_hat_x, r_hat_x)
            
        p = torch.bmm(G, v.unsqueeze(-1)).squeeze(-1)
        
        return R, p

    def deform(self, x, omega_i):
        """
        Map observation point x to canonical point x' using deformation field.
        x: (..., 3) observation coordinates
        omega_i: (..., latent_dim) latent code for frame i
        """
        # Concatenate x and omega_i for MLP input
        # Assuming MLP takes (x, omega) as input
        input_tensor = torch.cat([x, omega_i], dim=-1)
        
        # Get screw axis parameters (r, v)
        # Output shape: (..., 6)
        screw_params = self.deformation_mlp(input_tensor)
        r = screw_params[..., :3]
        v = screw_params[..., 3:]
        
        R, p = self.compute_se3_transform(r, v)
        
        # x' = R @ x + p
        # x is (..., 3), R is (..., 3, 3)
        x_prime = torch.bmm(R, x.unsqueeze(-1)).squeeze(-1) + p
        
        return x_prime

    def compute_jacobian_and_elastic_loss(self, x, omega_i):
        """
        Compute elastic regularization loss for a batch of points.
        """
        x.requires_grad_(True)
        
        # Forward pass to get canonical points
        x_prime = self.deform(x, omega_i)
        
        # Compute Jacobian J = d(x_prime) / d(x)
        # x_prime shape: (N, 3), x shape: (N, 3)
        # We need the Jacobian matrix for each point
        jac = autograd.grad(
            x_prime, x, 
            grad_outputs=torch.ones_like(x_prime), 
            create_graph=True, 
            retain_graph=True
        )[0] # Shape: (N, 3, 3)
        
        # Compute SVD of Jacobian
        # U, S, Vh = torch.linalg.svd(jac)
        # Note: torch.linalg.svd is available in newer PyTorch versions
        # For compatibility, we assume standard SVD exists
        U, S, Vh = torch.linalg.svd(jac)
        
        # Log of singular values
        log_S = torch.log(S + 1e-8)
        
        # L_elastic = ||log S||_F
        # Frobenius norm of the matrix log_S (diagonal)
        # Sum of squares of all elements in log_S
        elastic_loss_per_point = torch.sum(log_S**2, dim=-1) # Shape: (N,)
        
        # Robust loss (Geman-McClure)
        c = 0.03
        x_val = elastic_loss_per_point
        robust_loss = 2 * (x_val / c)**2 / ((x_val / c)**2 + 4)
        
        return robust_loss.mean()

    def render_frame(self, rays_o, rays_d, frame_idx, alpha):
        """
        Render a single frame using volume rendering.
        """
        # 1. Sample points along rays in observation space
        # rays_o: (B, 3), rays_d: (B, 3)
        # t_vals: (B, N_samples)
        # x_obs: (B, N_samples, 3)
        x_obs = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(2)
        
        # 2. Get latent codes
        omega_i = self.omega.weight[frame_idx].unsqueeze(0).expand(x_obs.shape[0], -1)
        psi_i = self.psi.weight[frame_idx].unsqueeze(0).expand(x_obs.shape[0], -1)
        
        # 3. Deform points to canonical space
        x_can = self.deform(x_obs, omega_i)
        
        # 4. Query Canonical NeRF
        # F(x, d, psi) -> sigma, color
        # Note: Canonical NeRF usually takes (x, d). Appearance modulation is handled inside F or via psi.
        sigma, color = self.canonical_nerf(x_can, rays_d, psi_i)
        
        # 5. Volume Rendering
        # Standard NeRF integration
        # weights = alpha * exp(-sum(alpha * dt))
        # color = sum(weights * color)
        rendered_color = volume_render(sigma, color, t_vals, rays_d)
        
        return rendered_color

    def train_step(self, rays_o, rays_d, frame_idx, alpha):
        """
        Single training step.
        """
        # Render
        pred_color = self.render_frame(rays_o, rays_d, frame_idx, alpha)
        gt_color = get_ground_truth(frame_idx) # Placeholder for GT image
        
        # Photometric Loss
        loss_rgb = torch.mean((pred_color - gt_color)**2)
        
        # Elastic Regularization
        # Sample points for regularization (can be same as ray samples or random)
        x_reg = sample_points_for_regularization() # (N_reg, 3)
        omega_reg = self.omega.weight[frame_idx].unsqueeze(0).expand(x_reg.shape[0], -1)
        
        # Compute Jacobian and Elastic Loss
        # We need to weight this by ray contribution, but for simplicity, 
        # we assume we compute it on the ray samples used for rendering.
        # Re-using ray samples for regularization is common.
        
        # Recompute deformation for ray samples to get Jacobian
        x_obs = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(2)
        x_obs_flat = x_obs.view(-1, 3)
        omega_flat = omega_i.unsqueeze(1).expand(-1, t_vals.shape[1], -1).view(-1, self.latent_dim)
        
        x_can_flat = self.deform(x_obs_flat, omega_flat)
        
        # Compute Jacobian
        x_obs_flat.requires_grad_(True)
        x_can_flat = self.deform(x_obs_flat, omega_flat)
        jac = autograd.grad(
            x_can_flat, x_obs_flat, 
            grad_outputs=torch.ones_like(x_can_flat), 
            create_graph=True, 
            retain_graph=True
        )[0]
        
        U, S, Vh = torch.linalg.svd(jac)
        log_S = torch.log(S + 1e-8)
        elastic_loss_per_sample = torch.sum(log_S**2, dim=-1)
        
        # Robust loss
        c = 0.03
        robust_elastic = 2 * (elastic_loss_per_sample / c)**2 / ((elastic_loss_per_sample / c)**2 + 4)
        
        # Weight by ray contribution (alpha from volume rendering)
        # This requires re-running the forward pass or storing weights
        # For pseudocode, we assume `ray_weights` are available from the rendering step
        # ray_weights shape: (B, N_samples)
        weighted_elastic = robust_elastic * ray_weights.view(-1)
        loss_elastic = torch.mean(weighted_elastic)
        
        # Background Regularization (if static points available)
        loss_bg = 0.0
        if static_points_available:
            x_static = get_static_points()
            omega_static = self.omega.weight[frame_idx].unsqueeze(0).expand(x_static.shape[0], -1)
            x_static_can = self.deform(x_static, omega_static)
            loss_bg = torch.mean((x_static_can - x_static)**2)
            
        # Total Loss
        lambda_el = 1e-3
        mu_bg = 1e-3
        loss = loss_rgb + lambda_el * loss_elastic + mu_bg * loss_bg
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        return loss.item()
```

## Subtopics

### [Coarse-to-Fine Optimization](13448-coarse-to-fine-optimization.md)
Coarse-to-Fine Optimization is a training strategy for deformable neural radiance fields that stabilizes convergence by gradually increasing the model's capacity to represent high-frequency details [G]. It addresses the difficulty of simultaneously optimizing complex geometry, texture, and non-rigid deformation from scratch by either decaying the weight of a coarse reconstruction loss relative to a fine-grained loss or by annealing the frequency components of the positional encoding used by the deformation network.

### [Template-Free NeRF (TFS-NeRF)](16781-template-free-nerf-tfs-nerf.md)
TFS-NeRF is a template-free 3D semantic NeRF method for reconstructing dynamic scenes from sparse or single-view RGB videos, specifically handling interactions between two or more entities (rigid, non-rigid, or deformable). It distinguishes itself from sibling methods like Nerfies by explicitly disentangling the motions of interacting entities and from LBS-based approaches like TAVA by using an Invertible Neural Network (INN) to predict Linear Blend Skinning (LBS) weights directly, thereby bypassing computationally expensive root-finding optimizations. This enables time-efficient training and semantically separable geometry reconstruction without relying on pre-defined template models (e.g., SMPL) or latent codes.

### [Non-rigid NeRF (NR-NeRF)](18544-non-rigid-nerf-nr-nerf.md)
Non-rigid NeRF (NR-NeRF) is a method for modeling time-varying scene appearance by decomposing a dynamic scene into a static canonical volume and a learned deformation field. It implements scene deformation as a per-frame ray bending operator, enabling novel view synthesis from monocular input sequences without requiring additional supervisory cues such as depth maps or scene flows. It distinguishes itself from sibling methods by explicitly modeling a per-scene rigidity flag to constrain rigid regions, thereby preventing unwanted deformation in static parts of the scene.

### [NeRFlow](18592-nerflow.md)
NeRFlow is a dynamic Neural Radiance Field method that models non-rigid scene deformation by predicting a continuous 3D scene flow field rather than explicit displacement offsets. It distinguishes itself from sibling methods like Nerfies by using infinitesimal velocity vectors integrated via Neural Ordinary Differential Equations (Neural ODE) to determine point trajectories, enabling temporally consistent novel view synthesis.

### Elastic Regularization
Elastic Regularization is a regularization technique for the deformation field that uses elastic energy formulations to prevent distortions and over-fitting, simplified by computing the Jacobian of the deformation field via automatic differentiation and regularizing its singular values [S2]. It is implemented as the Frobenius norm $\|J - R\|_F$, where $J$ is the Jacobian and $R$ is the closest rotation matrix. To penalize expansions more than contractions of the same factor, the method penalizes the log of the singular values directly [S2]. The matrix $M$ in the SVD derivation factors in reflections as negative singular values rather than a reflection in $U$ or $V$ [S2].

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive, requiring concurrent optimization of the canonical NeRF and deformation field. Full HD models trained on 8 V100 GPUs take approximately one week, while half-resolution models take 16 hours [S2].
*   **Memory Complexity:** Requires storing the canonical NeRF, deformation MLP, and per-frame latent codes. The deformation field is evaluated per sample, adding overhead to the standard NeRF rendering step.
*   **Performance:** Capable of photorealistic novel view synthesis for non-rigidly deforming subjects (e.g., human faces, hands) from casually captured monocular video [S2].
*   **Strengths:** Handles non-rigid deformation without explicit mesh or voxel grids; elastic regularization resolves ambiguities between motion and scaling; coarse-to-fine optimization avoids local minima; hard correspondences prevent drift [S2].
*   **Limitations:** Cannot handle topological changes (e.g., opening mouth widely) due to hard correspondences; limited to scenes with significantly smaller motion than implicit methods; prone to distortions without regularization [S1, unofficial][S2].
*   **When to use:** Suitable for reconstructing dynamic human subjects (selfies, performances) from monocular video where topology is preserved.
*   **When not to use:** Unsuitable for scenes with topological changes or large-scale non-rigid deformations that break the canonical template assumption.

## Background
Deformable Neural Radiance Fields (Nerfies) was introduced by Kevin Park et al. in 2021 [S2]. The method was developed to enable the creation of "nerfies," or free-viewpoint selfies, from casually captured photos and videos. It builds on the original Neural Radiance Fields (NeRF) by adding a continuous volumetric deformation field [S3, unofficial]. The work was presented at ICCV 2021 [S2]. It addresses the limitations of prior methods that either required multi-view supervision (D-NeRF) or used mesh/voxel-based deformations (DynamicFusion, Neural Volumes) [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S3] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
