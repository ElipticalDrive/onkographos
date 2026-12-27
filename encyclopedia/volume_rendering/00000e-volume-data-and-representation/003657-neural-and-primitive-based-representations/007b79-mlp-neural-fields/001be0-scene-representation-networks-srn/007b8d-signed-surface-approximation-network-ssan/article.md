# Signed Surface Approximation Network (SSAN)


## Overview
The Signed Surface Approximation Network (SSAN) is a module for 3D surface reconstruction that distills volumetric representations from Neural Radiance Fields (NeRFs) into a compact geometric and appearance model [S1, S2]. It enables the extraction of accurate 3D meshes and view-dependent appearance while maintaining real-time rendering capabilities [S1, S2]. Unlike its parent [Scene Representation Networks (SRN)](1150-scene-representation-networks-srn.md), which maps coordinates to feature vectors for general implicit representation, SSAN specifically predicts a Truncated Signed Distance Field (TSDF) approximation, normals, and appearance features to facilitate explicit mesh extraction via marching cubes [S2].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D coordinate $x \in \mathbb{R}^3$ [S2].
*   **SSAN Output:** A tuple $(\hat{t}, \hat{n}, \hat{f})$ where:
    *   $\hat{t} \in [-0.1, 0.1]$ is the TSDF approximation [S2].
    *   $\hat{n} \in S^2$ is the surface normal [S2].
    *   $\hat{f} \in [0, 1]^8$ is an 8-dimensional appearance feature vector [S2].
*   **Appearance Network Input:** The appearance features $\hat{f}$, the normal $\hat{n}$, and a viewing direction $d \in S^2$ [S2].
*   **Appearance Network Output:** View-dependent RGB color $\hat{c} \in [0, 1]^3$ [S2].

**Data Structures**
The SSAN is implemented as a neural network $\phi: \mathbb{R}^3 \rightarrow (\mathbb{R}, S^2, \mathbb{R}^8)$ [S2]. The appearance network $\eta: (\mathbb{R}^8, S^2, S^2) \rightarrow \mathbb{R}^3$ is a separate small neural network [S2].

**Algorithm**
1.  **Initialization:** Load a pretrained NeRF model to harness its rough 3D geometry approximation and rendered depth priors for optimization [S2].
2.  **Geometric and Appearance Prediction:** For a given 3D coordinate $x$, compute the SSAN output:
    $$ [\hat{t}, \hat{n}, \hat{f}] = \phi(x) $$
    where $\hat{t}$ is the truncated signed distance approximation, $\hat{n}$ is the normal, and $\hat{f}$ is the appearance feature [S2].
3.  **Color Rendering:** To render a view, compute the view-dependent color $\hat{c}$ using the appearance network $\eta$:
    $$ \hat{c} = \eta(\hat{f}, \hat{n}, d) $$
    where $d$ is the viewing direction [S2].

**Parameters**
*   **TSDF Range:** The output $\hat{t}$ is constrained to the range $[-0.1, 0.1]$ [S2].
*   **Appearance Feature Dimension:** 8-dimensional vector [S2].
*   **Feature Range:** $\hat{f} \in [0, 1]$ [S2].
*   **Color Range:** $\hat{c} \in [0, 1]$ [S2].

**Edge Cases and Pitfalls**
*   **TSDF Properties:** The TSDF approximation $\hat{t}$ is not required to be a mathematically well-defined distance function globally [S2]. However, it must have an accurate sign (positive outside, negative inside) and be smooth with near-constant derivatives close to the surface to ensure efficient marching cubes extraction [S2].
*   **Training Priors:** The method relies on the rough 3D approximation of scene geometry learned by the NeRF and priors such as rendered depths via volumetric rendering to guide the optimization [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SSAN(nn.Module):
    """
    Signed Surface Approximation Network.
    Maps 3D coordinates to TSDF, normal, and appearance features.
    """
    def __init__(self):
        super(SSAN, self).__init__()
        # Architecture of phi is not specified in the sources [G]
        # Standard implementation uses a small MLP mapping 3D coords to 12 outputs
        self.phi = nn.Sequential(
            nn.Linear(3, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 12)  # 1 (t) + 3 (n) + 8 (f)
        )

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (..., 3) representing 3D coordinates.
        Returns:
            t_hat: Tensor of shape (..., 1) in range [-0.1, 0.1]
            n_hat: Tensor of shape (..., 3) normalized to unit sphere
            f_hat: Tensor of shape (..., 8) in range [0, 1]
        """
        raw_output = self.phi(x)
        t_hat = raw_output[..., 0:1]
        n_hat = raw_output[..., 1:4]
        f_hat = raw_output[..., 4:12]

        # Ensure constraints
        t_hat = torch.clamp(t_hat, min=-0.1, max=0.1)
        n_hat = torch.nn.functional.normalize(n_hat, dim=-1)
        f_hat = torch.clamp(f_hat, min=0.0, max=1.0)

        return t_hat, n_hat, f_hat

class AppearanceNetwork(nn.Module):
    """
    Computes view-dependent color from features, normal, and viewing direction.
    """
    def __init__(self):
        super(AppearanceNetwork, self).__init__()
        # Architecture of eta is not specified in the sources [G]
        # Standard implementation uses a small MLP
        self.eta = nn.Sequential(
            nn.Linear(14, 128), nn.ReLU(),  # 8 (f) + 3 (n) + 3 (d)
            nn.Linear(128, 3)
        )

    def forward(self, f_hat, n_hat, d):
        """
        Args:
            f_hat: Tensor of shape (..., 8)
            n_hat: Tensor of shape (..., 3)
            d: Tensor of shape (..., 3) viewing direction
        Returns:
            c_hat: Tensor of shape (..., 3) in range [0, 1]
        """
        # Concatenate features, normal, and viewing direction
        input_features = torch.cat([f_hat, n_hat, d], dim=-1)
        c_hat = self.eta(input_features)
        c_hat = torch.clamp(c_hat, min=0.0, max=1.0)
        return c_hat
```

### Subtopics

#### Adaptively Placed Multi-Grid Scene Representation Network (APMGSRN)
Uses adaptive multi-grid placement for scene representation [G]. Choose when higher spatial adaptivity is needed [G]. [APMGSRN](11125-adaptively-placed-multi-grid-scene-representation-network-ap.md)

#### Multi-Decoder Scene Representation Network (MDSRN)
Employs multiple decoders for scene representation [G]. Choose when multi-modal or complex feature decoding is required [G]. [MDSRN](18687-multi-decoder-scene-representation-network-mdsrn.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Enables extraction of accurate 3D meshes and appearance while maintaining real-time rendering capabilities across various devices [S1, S2]. Harnesses rough 3D approximation and rendered depth priors from pretrained NeRFs [S2].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** When distilling NeRFs into geometrically accurate 3D meshes with real-time rendering is required [S1, S2].
*   **When not to use:** When explicit mesh extraction is not needed or when real-time rendering on diverse devices is not a constraint [G].

## Background
The Signed Surface Approximation Network (SSAN) was introduced by Rakotosaona et al. [S1, S2]. It is part of the NeRFMeshing approach, which distills Neural Radiance Fields into geometrically-accurate 3D meshes [S2]. The method builds on the premise that NeRFs provide a rough 3D approximation of scene geometry and useful priors such as rendered depths, which can be harnessed to train the SSAN for accurate surface and appearance extraction [S2].

## Sources
[S1] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S2] NeRFMeshing: Distilling Neural Radiance Fields into Geometrically-Accurate 3D Meshes, https://doi.org/10.1109/3dv62453.2024.00093, fetched 2026-10-29
