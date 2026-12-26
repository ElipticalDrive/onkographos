# Gaussian Splatting Deformation
## Overview
Gaussian Splatting Deformation extends static 3D Gaussian Splatting to render dynamic scenes by predicting time-dependent transformations for a canonical set of Gaussians [G]. It operates on explicit, rasterizable primitives rather than implicit volumetric fields, distinguishing it from sibling NeRF-based methods such as [Dynamic NeRF](21867-dynamic-nerf.md) [G].
## Shared principles
See [Deformation and Dynamic Modeling](21915-deformation-and-dynamic-modeling.md) for shared family principles [G].
The core mechanism maps canonical Gaussian parameters to time-dependent parameters using a deformation network [G]. For each Gaussian, spatial and temporal embeddings are concatenated and passed through an MLP to predict offsets for position, rotation, and scale [G]. These offsets are applied to the canonical parameters, with quaternions normalized after multiplication to maintain unit length [G].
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
        
        # Standard 3DGS rasterization (not given in sources)
        image = renderer(gaussians, camera_params)
        return image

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
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    return torch.stack([w, x, y, z], dim=-1)
```
## Subtopics

### [Sparse-Controlled 3D Gaussian Splatting](6145-sparse-controlled-3d-gaussian-splatting.md)
Uses sparse control points to drive deformation via spatial interpolation, decoupling deformation from individual Gaussian features for compactness and editability [G]. Choose it when compact representation and explicit motion editing are required [G].

### [Deformable 3DGS](6866-deformable-3dgs.md)
Uses a direct MLP deformation network conditioned on canonical position and time to predict offsets for position, scale, and rotation [G]. Choose it when end-to-end learnability and dense geometric control are prioritized over explicit editing [G].

### Drive-GS
An end-to-end driving simulator method that leverages Gaussian Splatting for autonomous driving simulation [S1, unofficial].

### 4D-Driving-GS
A method that drives time-of-day and weather conditioning for closed-loop simulation using Gaussian Splatting [S1, unofficial].

## Background
The family originates from the extension of 3D Gaussian Splatting [G] to dynamic scenes. Early works like Deformable 3DGS established the paradigm of learning deformation fields for Gaussian primitives [G]. The field has since expanded into specialized applications for autonomous driving simulation, such as Drive-GS and 4D-Driving-GS [S1, unofficial], which integrate sensor realism and environmental conditioning.
## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
