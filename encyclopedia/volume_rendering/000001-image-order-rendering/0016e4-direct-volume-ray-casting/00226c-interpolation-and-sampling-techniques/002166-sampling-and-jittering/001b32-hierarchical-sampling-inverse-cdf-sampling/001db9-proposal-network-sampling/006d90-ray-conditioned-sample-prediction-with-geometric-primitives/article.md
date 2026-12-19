# Ray-Conditioned Sample Prediction with Geometric Primitives

Also called: E_phi network, HyperReel sampling

## Overview
This method predicts sample locations for volume rendering by intersecting input rays with predicted geometric primitives, ensuring multi-view consistency and efficient sampling [S1]. It differs from sibling methods like [Occupancy Proposal Sampling](14956-occupancy-proposal-sampling.md) by explicitly modeling sample positions as intersections with world-space primitives (planes or spheres) rather than discrete probability distributions or occupancy grids [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$ and direction $\vec{\omega}$ [S1].
*   **Output:** A set of $n$ sample points $\{\mathbf{x}_k\}_{k=1}^n$ [S1].

**Data Structures:**
*   **Ray Representation:** Plücker coordinates $\mathbf{r} = (\vec{\omega}, \vec{\omega} \times \mathbf{o})$ [S1].
*   **Network $E_\phi$:** A 6-layer Multi-Layer Perceptron (MLP) with 256 hidden units and Leaky ReLU activations [S1].
*   **Geometric Primitives $G_k$:** Defined in the world coordinate frame and parameterized by the input ray [S1].
    *   For forward-facing scenes: $n=32$ axis-aligned z-planes [S1].
    *   For other scenes: $n=32$ concentric spherical shells centered at the origin [S1].
*   **Offsets:** Per-sample displacement vectors $\mathbf{e}_k$ [S1].
*   **Scalars:** Per-sample scalar values $\delta_k$ [S1].

**Steps:**
1.  **Reparameterize Ray:** Convert ray origin $\mathbf{o}$ and direction $\vec{\omega}$ into Plücker coordinates:
    $$ \mathbf{r} = \text{Plucker}(\mathbf{o}, \vec{\omega}) = (\vec{\omega}, \vec{\omega} \times \mathbf{o}) $$
    [S1]
2.  **Predict Primitives:** Pass $\mathbf{r}$ through network $E_\phi$ to predict parameters for $n$ geometric primitives $\{G_1, \dots, G_n\}$ [S1].
3.  **Intersect Ray:** Compute initial sample points $\mathbf{x}_k$ by intersecting the ray with each primitive $G_k$:
    $$ \mathbf{x}_k = \text{inter}(G_k; \mathbf{o}, \vec{\omega}) $$
    [S1]
    *Note: $\text{inter}$ is a differentiable operation [S1].*
4.  **Predict Offsets and Scalars:** The network also outputs per-sample displacement vectors $\mathbf{e}_k$ and scalar values $\delta_k$ [S1].
5.  **Compute Displacement:** Calculate the final displacement $\mathbf{d}_k$ by scaling the offset $\mathbf{e}_k$ with the sigmoid of $\delta_k$:
    $$ \mathbf{d}_k = \gamma(\delta_k) \mathbf{e}_k $$
    where $\gamma$ is the sigmoid operator [S1].
6.  **Update Samples:** Add the displacement to the initial intersection points:
    $$ \mathbf{x}_k^{\text{new}} = \mathbf{x}_k + \mathbf{d}_k $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class RayConditionedSampler(nn.Module):
    def __init__(self, num_primitives=32, scene_type='forward'):
        super().__init__()
        self.num_primitives = num_primitives
        self.scene_type = scene_type
        # 6-layer MLP, 256 hidden units, Leaky ReLU [S1]
        layers = [nn.Linear(6, 256), nn.LeakyReLU()]
        for _ in range(5):
            layers.append(nn.Linear(256, 256))
            layers.append(nn.LeakyReLU())
        # Outputs: primitive params (1 per prim), offsets (3 per prim), scalars (1 per prim)
        out_dim = num_primitives * (1 + 3 + 1)
        layers.append(nn.Linear(256, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, ray_origins, ray_directions):
        # 1. Reparameterize to Plucker coordinates: r = (omega, omega x o) [S1]
        cross = torch.cross(ray_directions, ray_origins, dim=-1)
        plucker = torch.cat([ray_directions, cross], dim=-1)

        # 2. Predict network outputs
        out = self.net(plucker)

        # 3. Split outputs
        prim_params = out[..., :self.num_primitives]
        offsets = out[..., self.num_primitives : self.num_primitives * 4]
        scalars = out[..., self.num_primitives * 4 :]

        # 4. Intersect ray with primitives to get initial points [S1]
        if self.scene_type == 'forward':
            # Axis-aligned z-planes: z = z_k
            z_planes = prim_params
            w_z = ray_origins[..., 2:3] # Note: ray direction z-component
            # Avoid division by zero for degenerate rays [G]
            w_z = torch.clamp(w_z, min=1e-8)
            t = (z_planes - ray_origins[..., 2:3]) / w_z
            initial_points = ray_origins.unsqueeze(1) + t.unsqueeze(-1) * ray_directions.unsqueeze(1)
        else:
            # Concentric spherical shells: |x|^2 = r_k^2
            radii = prim_params
            radii_sq = radii ** 2
            o_dot_w = torch.sum(ray_origins * ray_directions, dim=-1, keepdim=True)
            o_sq = torch.sum(ray_origins ** 2, dim=-1, keepdim=True)
            # Quadratic: t^2 + 2(o.w)t + |o|^2 - r^2 = 0
            disc = o_dot_w ** 2 - (o_sq - radii_sq)
            disc = torch.clamp(disc, min=0.0)
            sqrt_disc = torch.sqrt(disc)
            t1 = -o_dot_w - sqrt_disc
            t2 = -o_dot_w + sqrt_disc
            # Pick smallest positive t [G]
            t = torch.where(t1 > 0, t1, t2)
            t = torch.where(t2 > 0, t2, t)
            initial_points = ray_origins.unsqueeze(1) + t.unsqueeze(-1) * ray_directions.unsqueeze(1)

        # 5. Compute displacement: d_k = sigmoid(delta_k) * e_k [S1]
        weights = torch.sigmoid(scalars).unsqueeze(-1)
        displacements = weights * offsets

        # 6. Update samples: x_k_new = x_k + d_k [S1]
        final_points = initial_points + displacements

        return final_points, scalars
```

**Parameters:**
*   **Network Architecture:** 6-layer MLP, 256 hidden units, Leaky ReLU [S1].
*   **Number of Primitives:** 32 [S1].
*   **Initialization:** Scalar values $\delta_k$ are initialized to negative values to keep the sigmoid output close to 0 and gradients small, preventing premature unmasking of point offsets [S1].

**Edge Cases and Pitfalls:**
*   **Initialization:** Failing to initialize $\delta_k$ to negative values may cause the network to unmask point offsets prematurely during training [S1].
*   **Ray-Primitive Intersection:** The intersection operation must be differentiable [S1]. Degenerate rays (e.g., $w_z=0$ for z-planes) require numerical stabilization to avoid division by zero [G].

## Operating characteristics
*   **Time Complexity:** The method requires a single forward pass through the network $E_\phi$ per ray, followed by $n$ intersection calculations [S1]. This is significantly faster than importance sampling methods that require hundreds or thousands of queries per ray [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Enables real-time rendering with low sample counts [S1].
*   **Strengths:** Multi-view consistency is inherent because primitives are defined in world space; if two rays observe the same point, the network predicts the same primitive [S1]. Flexible modeling of complex view-dependent appearance, such as distorted refractions [S1].
*   **Limitations:** The initial sample points lie along the ray, which may be less flexible than other methods [S1].

## Background
*   **Origin:** Introduced in "HyperReel: High-Fidelity 6-DoF Video with Ray-Conditioned Sampling" [S1].
*   **History:** Developed to address the high sample counts required by traditional importance sampling in volume rendering [S1].
*   **Usage:** Used for high-fidelity 6-DoF video synthesis, including static and dynamic settings [S1].

## Sources
[S1] HyperReel: High-Fidelity 6-DoF Video with Ray-Conditioned Sampling, https://doi.org/10.1109/cvpr52729.2023.01594, fetched 2026-10-26
