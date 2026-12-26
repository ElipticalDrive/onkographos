# Deformable 3DGS

Also called: 4D Gaussian Splatting / Deformable 3DGS, Deformable 3D-GS, Deformable 3DGS / Deformable 3DGS, Deformable 3DGS / Dynamic 3DGS, Dynamic 3D Gaussian Splatting (Deformation Field)

## Overview
Deformable 3DGS is a dynamic scene representation method that extends static 3D Gaussian Splatting by introducing a time-dependent deformation field to model temporal variations in geometry and appearance [S1][S3, S4, unofficial]. It solves the problem of rendering dynamic scenes (e.g., moving people, fluids) by mapping a static set of "canonical" 3D Gaussians to time-varying observation-space parameters via a neural network [S4, S5, unofficial]. Unlike sibling methods that may use explicit 4D primitives or cage-based proxies, Deformable 3DGS relies on an MLP deformation network conditioned on canonical position and time to predict offsets for position, rotation, and scale [S1][S3, unofficial]. It is distinguished from alternatives like [4D Gaussian Splatting](16173-deformation-network-for-4d-gaussian-splatting.md) (which often uses HexPlane/4D K-Planes) by its direct per-Gaussian MLP approach, and from [Cage-based Deformation for 3DGS](20315-cage-based-deformation-for-3dgs.md) by its lack of explicit proxy meshes [S3, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of canonical 3D Gaussians $G_g = \{\mu_g, q_g, s_g, \sigma_g, c_g\}$ initialized from a static reconstruction (typically at $t=0$) [S5, unofficial]. A timestamp $t$ for the target frame [S4, unofficial].
*   **Output:** Deformed Gaussian parameters $\{\mu_g(t), q_g(t), s_g(t)\}$ ready for standard 3DGS rasterization [S5, unofficial].

**Data Structures:**
1.  **Canonical Gaussians:** Stored as learnable parameters [G].
    *   $\mu_g \in \mathbb{R}^{N \times 3}$: Canonical mean positions.
    *   $q_g \in \mathbb{R}^{N \times 4}$: Canonical rotations (quaternions).
    *   $s_g \in \mathbb{R}^{N \times 3}$: Canonical scales.
    *   $\sigma_g \in \mathbb{R}^{N}$: Opacities.
    *   $c_g \in \mathbb{R}^{N \times L}$: Spherical Harmonics coefficients [S5, unofficial].
2.  **Deformation Network ($D_\theta$):** An MLP that takes embedded spatial and temporal features as input and outputs deformation offsets [S5, unofficial].
3.  **Embedders:**
    *   Spatial Embedder ($E_p$): Maps $\mu_g$ to a feature vector [G].
    *   Temporal Embedder ($E_t$): Maps $t$ to a feature vector [S5, unofficial].

**Numbered Steps:**
1.  **Embedding:** Compute spatial features $f_p = E_p(\mu_g)$ and temporal features $f_t = E_t(t)$ [S5, unofficial].
2.  **Concatenation:** Combine features: $f_{input} = \text{Concat}(f_p, f_t)$ [S5, unofficial].
3.  **Offset Prediction:** Pass $f_{input}$ through the deformation network $D_\theta$ to predict offsets:
    $$ (\delta\mu, \delta q, \delta s) = D_\theta(f_{input}) $$
    where $\delta\mu \in \mathbb{R}^{N \times 3}$, $\delta q \in \mathbb{R}^{N \times 4}$, and $\delta s \in \mathbb{R}^{N \times 3}$ [S1][S5, unofficial].
4.  **Parameter Update:**
    *   **Position:** $\mu_g(t) = \mu_g + \delta\mu$ [S1][S5, unofficial].
    *   **Rotation:** $q_g(t) = q_g \cdot \delta q$ (Quaternion multiplication), followed by normalization to unit length [S5, G, unofficial].
    *   **Scale:** $s_g(t) = s_g + \delta s$ [S5, unofficial].
5.  **Rendering:** Use the deformed parameters $\{\mu_g(t), q_g(t), s_g(t), \sigma_g, c_g\}$ in the standard 3DGS rasterization pipeline [S5, unofficial].

**Formulas:**
The core deformation equation is defined as [S1][S5, unofficial]:
$$ (\Delta \mu_j, \Delta q_j, \Delta s_j) = F_\theta(\mu_j, t) $$
$$ \mu_j(t) = \mu_j + \Delta \mu_j $$
$$ q_j(t) = q_j \cdot \Delta q_j $$
$$ s_j(t) = s_j + \Delta s_j $$
Where $F_\theta$ is the deformation network, $\mu_j$ is the canonical position, $t$ is time, and $\Delta$ denotes the predicted offset [S1].

**Parameters:**
*   **Annealing Smooth Training:** A strategy used to smooth rendering jitters caused by inconsistent scenes across frames [S4, unofficial].
*   **Hidden Dimension:** Typically 64 in standard implementations [G].

**Edge Cases and Pitfalls:**
*   **Quaternion Normalization:** After multiplying $q_g \cdot \delta q$, the result must be normalized to maintain unit length [G].
*   **Temporal Consistency:** Inconsistent deformations across frames can cause flickering; addressed via annealing smooth training [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class Deformable3DGS:
    def __init__(self, num_gaussians, hidden_dim=64):
        """
        Initialize the Deformable 3DGS representation.
        
        Args:
            num_gaussians (int): Number of canonical Gaussians.
            hidden_dim (int): Hidden dimension for the deformation MLP.
        """
        self.num_gaussians = num_gaussians
        
        # Canonical Gaussian parameters (initialized from static 3DGS or t=0)
        # mu: (N, 3), q: (N, 4), s: (N, 3), sigma: (N, 1), c: (N, L)
        self.mu = nn.Parameter(torch.randn(num_gaussians, 3))
        self.q = nn.Parameter(torch.randn(num_gaussians, 4)) # Normalized later
        self.s = nn.Parameter(torch.randn(num_gaussians, 3))
        self.sigma = nn.Parameter(torch.ones(num_gaussians, 1))
        self.c = nn.Parameter(torch.randn(num_gaussians, 10)) # Example SH degree 1
        
        # Deformation Network D_theta
        # Input: Spatial Embedding + Temporal Embedding
        # Output: Delta_mu (3), Delta_q (4), Delta_s (3)
        self.deformation_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 10) # 3 + 4 + 3
        )
        
        # Spatial and Temporal Embedders (simplified as linear layers for demonstration)
        self.spatial_embed = nn.Linear(3, hidden_dim)
        self.temporal_embed = nn.Linear(1, hidden_dim)

    def get_deformed_params(self, t):
        """
        Compute deformed Gaussian parameters for a given time t.
        
        Args:
            t (torch.Tensor): Timestamp tensor of shape (B,) or scalar.
            
        Returns:
            mu_t (torch.Tensor): Deformed positions (N, 3).
            q_t (torch.Tensor): Deformed rotations (N, 4).
            s_t (torch.Tensor): Deformed scales (N, 3).
        """
        # 1. Embeddings
        # Spatial embedding of canonical position
        ep = self.spatial_embed(self.mu) # (N, hidden_dim)
        
        # Temporal embedding
        # Reshape t to (N, 1) if scalar, or broadcast
        if t.dim() == 0:
            t = t.expand(self.num_gaussians, 1)
        et = self.temporal_embed(t) # (N, hidden_dim)
        
        # Concatenate embeddings
        input_feat = torch.cat([ep, et], dim=-1) # (N, 2*hidden_dim)
        
        # 2. Predict Offsets
        offsets = self.deformation_net(input_feat) # (N, 10)
        
        # Split offsets
        delta_mu = offsets[:, :3]
        delta_q = offsets[:, 3:7]
        delta_s = offsets[:, 7:10]
        
        # 3. Update Parameters
        # Position: mu(t) = mu + delta_mu
        mu_t = self.mu + delta_mu
        
        # Rotation: q(t) = q * delta_q (Quaternion multiplication)
        q_t = quaternion_multiply(self.q, delta_q)
        q_t = q_t / torch.norm(q_t, dim=-1, keepdim=True) # Normalize to unit quaternion [G]
        
        # Scale: s(t) = s + delta_s
        s_t = self.s + delta_s
        
        return mu_t, q_t, s_t

    def forward(self, t, camera_params, renderer):
        """
        Render the scene at time t.
        
        Args:
            t (float): Timestamp.
            camera_params (dict): Camera pose and intrinsics.
            renderer (function): 3DGS rasterization function.
            
        Returns:
            rendered_image (torch.Tensor): Rendered RGB image.
        """
        mu_t, q_t, s_t = self.get_deformed_params(t)
        
        # Combine with static parameters
        gaussians = {
            'means': mu_t,
            'quats': q_t,
            'scales': s_t,
            'opacities': self.sigma,
            'colors': self.c
        }
        
        # Standard 3DGS rasterization pipeline (not given in sources)
        # image = renderer(gaussians, camera_params)
        return gaussians

def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions q1 and q2.
    q = [w, x, y, z]
    """
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + z1*w2 + x1*y2 - y1*x2
    
    return torch.stack([w, x, y, z], dim=-1)
```

## Subtopics

### [VolSegGS](10433-volseggs.md)
VolSegGS is a method for segmenting and tracking structures across timesteps in dynamic volumetric scenes by representing the scene as deformable 3D Gaussians, thereby sidestepping the memory constraints associated with grid-based representations. It distinguishes itself from sibling methods by employing a two-level segmentation strategy guided by an affinity field network, which allows it to split segments beneath thin, semi-transparent layers and resolve inner color variations that confuse 2D-prompt-based approaches. Unlike 4DGS, which relies on expensive k-NN regularization for explicit 4D Gaussians, VolSegGS uses a hybrid deformation network that provides spatial smoothness naturally, offering a balance between real-time rendering performance and segmentation accuracy.

### [Deformation Network for 4D Gaussian Splatting](16173-deformation-network-for-4d-gaussian-splatting.md)
A neural network module that predicts the time-dependent evolution of 3D Gaussian primitives (position, scale, rotation, opacity, and spherical harmonic coefficients) from static canonical parameters and time. It solves the problem of rendering dynamic scenes by mapping canonical Gaussians to observation space via learned deformation offsets. It is distinguished from sibling methods by its specific Trunk-Branch architecture driven by fused spatiotemporal features and explicit positional encoding buffers, contrasting with cage-based approaches [20315-cage-based-deformation-for-3dgs.md] or local MLP architectures [16236-mlp-architecture-for-local-deformation.md].

### [Cage-based Deformation for 3DGS](20315-cage-based-deformation-for-3dgs.md)
Cage-based deformation for 3DGS (GSDeformer) is a real-time method that transfers geometric deformation from a proxy point cloud to a trained 3D Gaussian Splatting (3DGS) scene without retraining. It solves the problem of accurately modeling large bending deformations, which standard mean-only optimization fails to capture, by splitting Gaussians and transforming their covariances. Unlike sibling methods such as [Deformation Network for 4D Gaussian Splatting](16173-deformation-network-for-4d-gaussian-splatting.md) or [VolSegGS](10433-volseggs.md) which only optimize existing Gaussians, GSDeformer explicitly subdivides ellipsoids to handle complex curvature.

### SplineGS
A method that replaces discrete per-frame deformation with a smooth spline modeling the trajectory of each primitive's center and rotation as a function of time, ensuring physically plausible, smooth motion with fewer parameters [S6, unofficial]. Formula: $\mu_i(t) = \sum_{k=0}^K \mathbf{B}_k(t) \mathbf{p}_{i,k}$, where $\mathbf{B}_k$ are B-spline basis functions and $\mathbf{p}_{i,k}$ are control points [S6, unofficial].

### MLP Architecture for Local Deformation
A neural network that takes local body pose and latent codes to predict residual transformations (translation, rotation) and shading for Gaussians [S7]. Input: Concatenation of local body pose vector $\theta_t$ and per-Gaussian learnable latent features $l$. Hidden Layers: 2 hidden layers, 64 neurons each, ReLU activations [S7]. Output Heads: 3 separate heads, each with 2 layers [S7]. Outputs: 1) Translation vector $t_{mlp}$, 2) Rotation quaternion $q_{mlp}$, 3) Scaling factor $s$. Uses latent codes $l$ instead of position as input to the MLP, which leads to better performance [S7].

### Scale-Adaptive Gaussian Fitting for Dynamic 3DGS
Applying the scale-adaptive Gaussian fitting method as a plug-in to dynamic 3DGS models to solve zoom-out dilation without disturbing the deformation network [S8]. Scaffold-GS and Pixel-GS lack multi-scale deformation, compromising robustness for unseen settings [S8].

### E-D3DGS
Embeds between Gaussian band and MLP for deformation prediction [S4, unofficial]. Assigns each Gaussian a latent learnable embedding for unique characteristics and uses typical temporal embeddings for different frames [S4, unofficial]. MLP takes latent and temporal embeddings to predict changes in position, scale, and rotation [S4, unofficial]. Separately conducts deformation for coarse and fine motions: leverages a 1D feature grid for N frames and interpolates temporally to decode embedding for fine deformation; downsamples feature grid for coarse deformation [S4, unofficial]. Local Smoothness Regularization: encourages nearby Gaussians to conduct similar deformation to capture textures and fine details [S4, unofficial].

### SP-GS
Groups 3D Gaussians into superpoints using a Property Reconstruction Loss [S4, unofficial]. The deformation network takes canonical position of superpoints and time as input to predict deformation, applied to Gaussians within superpoints [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is real-time compatible as it uses the standard 3DGS rasterization pipeline, with the added cost of evaluating the deformation MLP per Gaussian per frame [S1][S3, unofficial].
*   **Memory Complexity:** Requires storing canonical Gaussian parameters plus the weights of the deformation network and embedders [S5, unofficial].
*   **Measured Performance:** On D-NeRF bouncingballs with a 40k schedule: PSNR 41.38, SSIM 0.996, LPIPS 0.008 [S1].
*   **Strengths:** Real-time rendering capability; handles complex dynamic scenes; no need for explicit 4D primitives [S1][S3, unofficial].
*   **Limitations:** May suffer from rendering jitters if not properly regularized (addressed by Annealing Smooth Training) [S4, unofficial].
*   **When to use:** Dynamic scenes with continuous motion (people, fluids) [S2, unofficial].

## Background
Deformable 3DGS was introduced by Yang et al. in CVPR'24 [S3, unofficial]. It extends the 3D-GS framework to canonical space and leverages a deformation MLP network to learn the offsets of the canonical 3D-GS to the final 3D shape [S4, unofficial]. It is the first method to introduce the deformation field to 3D-GS in this specific manner [S4, unofficial]. It is used for dynamic scene reconstruction and novel view synthesis [S2, S4, unofficial].

## Sources
[S1] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S4] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S5] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S6] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S7] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S8] Mipmap-GS: Let Gaussians Deform with Scale-Specific Mipmap for Anti-Aliasing Rendering, https://doi.org/10.1109/3dv66043.2025.00091, fetched 2026-10-27
