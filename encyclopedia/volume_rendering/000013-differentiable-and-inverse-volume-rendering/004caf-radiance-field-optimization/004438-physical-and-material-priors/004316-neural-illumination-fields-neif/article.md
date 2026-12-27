# Neural Illumination Fields (NeIF)
## Overview
Neural Illumination Fields (NeIF) is a fully differentiable framework that represents 3D ambient illumination as a continuous volumetric radiance field, treating each sample in the surrounding 3D environment as a light emitter [S1]. Unlike methods that assume illumination originates from an infinite distance (e.g., environment maps or Spherical Gaussians) or per-point local maps (e.g., NeILF), NeIF models the spatial position of illumination to naturally handle environment occlusion and directional lighting [S1]. It serves as a plug-and-play module for NeRF-style renderers, enabling the decomposition of object materials from complex, occluded environmental lighting [S1].

## How it works
**Inputs:** A set of posed input images of an object under static illumination, and optionally a background scene or guidance [S1].
**Outputs:** A Neural Illumination Field (NeIF) representing the volumetric radiance of the environment, and material parameters (diffuse color, roughness) for the object [S1].

**Data Structures:**
1. **Geometry:** Represented as a zero-level set using a Signed Distance Function (SDF) network, typically initialized from existing methods like Yariv et al. (2020) [S1].
2. **Material MLP ($M$):** A neural network mapping 3D surface position $x_s$ to material parameters: roughness $\rho \in [0, 1]$ and diffuse color $C_d \in [0, 1]^3$ [S1].
3. **Ambient MLP ($R$):** A neural network approximating the 5D volumetric radiance field [S1]. It maps a 3D position $x$ and a direction $l$ (incoming ray direction) to color $c$ and volume density $\sigma$: $R: (x, l) \rightarrow (c, \sigma)$ [S1].
4. **Integrated Lobe Encoding (ILE):** A feature representation used to encode coordinates within a conical frustum defined by the specular lobe, reducing computational cost for high-frequency roughness variations [S1].

**Numbered Steps:**
1. **Geometry Reconstruction:** Acquire the object’s geometry from input images using an existing SDF-based method (e.g., Yariv et al. 2020) [S1].
2. **Surface Sampling:** For a specific surface point $x_s$, determine the reflection direction $l_r$ based on the view direction and surface normal [S1].
3. **Specular Lobe Definition:** Define a 3D specular lobe centered on $l_r$ with a width determined by the material roughness $\rho$ [S1].
4. **Ray Tracing and Encoding:** Trace incoming rays within this specular lobe [S1]. Sample points $r(t)$ along these rays and apply Integrated Lobe Encoding (ILE) to the coordinates of these samples to generate features [S1].
5. **Radiance Field Query:** Feed the ILE features into the Ambient MLP $R$ to predict the color $c(r(t), l)$ and volume density $\sigma(r(t))$ for each sample point $r(t)$ in the environment [S1].
6. **Volume Rendering (Specular Integration):** Integrate the predicted radiance direction-wise using volume rendering to compute the specular color $C_s$ [S1]. The integration accumulates density and color along the ray $r(t) = x_s + tl$ [S1]:
   $$
   C_s(x_s, l) = \int_{t_n}^{t_f} T(t) \sigma(r(t)) c(r(t), l) dt
   $$
   where $T(t)$ is the accumulated transmittance:
   $$
   T(t) = \exp \left( - \int_{t_n}^{t} \sigma(r(s)) ds \right)
   $$
   The near bound $t_n$ is ideally set to 0 (infinitely close) and the far bound $t_f$ to $\infty$ (infinitely distant) [S1].
7. **Material Decomposition:** Query the Material MLP $M$ at $x_s$ to obtain diffuse color $C_d$ and roughness $\rho$ [S1].
8. **Final Color Composition:** Combine the computed specular color $C_s$ with the diffuse color $C_d$ to render the final pixel color [S1].
9. **Optimization:** Jointly optimize the NeIF representation ($R$) and object materials ($M$) in two stages: first optimize geometry, then jointly optimize NeIF and materials [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

class NeuralIlluminationField:
    def __init__(self, geometry_sdf, material_mlp, ambient_mlp):
        self.geometry = geometry_sdf
        self.material_mlp = material_mlp
        self.ambient_mlp = ambient_mlp

    def get_material_params(self, x_s):
        # Material MLP M: x_s -> (rho, Cd)
        raw = self.material_mlp(x_s)
        rho = raw[..., 0]
        Cd = raw[..., 1:4]
        return rho, Cd

    def compute_reflection_direction(self, view_dir, normal):
        # Reflection direction l_r = 2(n . v)n - v
        return 2.0 * torch.sum(normal * view_dir, dim=-1, keepdim=True) * normal - view_dir

    def render_specular(self, x_s, view_dir, normal):
        l_r = self.compute_reflection_direction(view_dir, normal)
        rho, Cd = self.get_material_params(x_s)

        # Sample rays within specular lobe
        # Note: Exact Integrated Lobe Encoding (ILE) formulation is omitted per source [S1]
        # Standard practice uses hierarchical positional encodings for coordinates in the conical frustum.
        num_samples = 64
        dirs = F.normalize(torch.randn(num_samples, 3, device=x_s.device), dim=-1)
        # Blend towards reflection direction based on roughness
        dirs = F.normalize(dirs * rho + l_r * (1.0 - rho), dim=-1)
        t = torch.rand(num_samples, 1, device=x_s.device) * 10.0
        samples = x_s + t * dirs

        # Query Ambient MLP R: (x, l) -> (c, sigma)
        c, sigma = self.ambient_mlp(samples, dirs)

        # Volume rendering integration: Cs = int T(t) sigma c dt
        dt = 0.1
        alphas = 1.0 - torch.exp(-sigma * dt)
        Ts = torch.cumprod(1.0 - alphas + 1e-10, dim=0)
        Ts = torch.cat([torch.ones(1, device=alphas.device), Ts[:-1]], dim=0)
        contributions = Ts.unsqueeze(-1) * alphas.unsqueeze(-1) * c
        Cs = torch.sum(contributions, dim=0)
        return Cs, Cd

    def render(self, x_s, view_dir, normal):
        Cs, Cd = self.render_specular(x_s, view_dir, normal)
        # Combine specular and diffuse color
        C_final = Cd + Cs
        return C_final
```

**Parameters:**
* **Roughness ($\rho$):** Scalar in $[0, 1]$, controls the width of the specular lobe [S1].
* **Diffuse Color ($C_d$):** Vector in $[0, 1]^3$ [S1].
* **Near/Far Bounds ($t_n, t_f$):** Ideally $t_n \to 0$ and $t_f \to \infty$ [S1].

**Edge Cases and Pitfalls:**
* **Material-Light Ambiguity:** Without background guidance ("w/o BG"), the method may fail to disentangle material from light, leading to incorrect white balance (e.g., confusing a red object with red incident light) [S1].
* **High-Frequency Variations:** Without Integrated Lobe Encoding (ILE), the method struggles to handle high-frequency variations related to roughness [S1].

## Operating characteristics
* **Complexity:** The method uses Integrated Lobe Encoding (ILE) to reduce computational cost compared to naive sampling of the specular lobe [S1].
* **Performance:** NeIF renders photo-realistic views and recovers precise ambient illumination, outperforming NeILF and Ne-Env in complex 3D environments [S1].
* **Strengths:** Handles environment occlusion and directional lighting naturally by modeling the 3D position of illumination [S1]. It is a plug-and-play module for NeRF (e.g., Mip-NeRF), allowing objects to be placed in new 3D environments with realistic reflections [S1].
* **Limitations:** Without background guidance, material-light decomposition is ambiguous [S1].
* **When to use:** When realistic specular reflections and accurate material decomposition in complex, occluded environments are required, and the object can be isolated or masked [S1].
* **When not to use:** When background guidance is unavailable and white balance accuracy is critical [S1].

## Background
Neural Illumination Fields (NeIF) was proposed to address limitations in previous illumination representations [S1]. Traditional methods like environment maps and Spherical Gaussians assume illumination is infinitely far away, failing to handle environment occlusion [S1]. NeILF modeled incident illumination per surface point but ignored spatial constraints, leading to material-lighting ambiguity [S1]. NeIF, introduced in [S1], models 3D ambient illumination as volumetric radiance fields, treating each sample as a light emitter. It builds on Neural Radiance Fields (NeRF) and implicit neural representations [S1].

## Sources
[S1] A Pre-convolved Representation for Plug-and-Play Neural Illumination Fields, https://doi.org/10.1609/aaai.v38i7.28618, fetched 2026-10-29
