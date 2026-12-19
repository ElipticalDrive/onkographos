# Scene Representation Networks (SRN)

Also called: Implicit Neural Scene Representations, SRN (Scene Representation Networks), Semantic Ray Neural Networks

## Overview
Scene Representation Networks (SRN) represent a continuous 3D scene as an opaque surface implicitly defined by a multi-layer perceptron (MLP) that maps 3D world coordinates to a feature vector [S1, S5]. Unlike voxel-based methods, SRN uses a differentiable ray-marching algorithm to find the closest point of intersection with the learned implicit surface and an additional MLP to regress color, enabling end-to-end training from multiple posed 2D images without depth or shape supervision [S4, unofficial][S5]. It sets itself apart from its sibling [NeRF MLP Architecture](910-nerf-mlp-architecture.md) by modeling the scene as a single opaque surface with view-independent color (or simple view-dependent via feature mapping) rather than a volumetric density field, and from [SIREN Neural Field](1250-siren-neural-field.md) by utilizing a specific recurrent ray-marching strategy to determine surface depth [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ posed 2D images $\{I_i\}$ with known camera intrinsics and extrinsics. Optionally, a low-dimensional latent embedding vector $\mathbf{z}$ for scene instance optimization [S2, unofficial][S5].
*   **Output:** A rendered 2D image matching the input view, and a continuous 3D scene representation encoded in network weights [S5].

**Data Structures:**
1.  **SRN Network ($F_{SRN}$):** A fully connected MLP [S5].
    *   Input: 3D world coordinate $\mathbf{x} \in \mathbb{R}^3$.
    *   Output: Feature vector $\mathbf{v} \in \mathbb{R}^n$ [S5].
    *   Weights: $\mathbf{w} \in \mathbb{R}^l$ [S5].
2.  **RGB Renderer ($F_{RGB}$):** A fully connected MLP [S5].
    *   Input: Feature vector $\mathbf{v}$.
    *   Output: RGB color $\mathbf{c} \in \mathbb{R}^3$ [S5].
3.  **Hypernetwork ($H_N$):** (Optional, for multi-instance/generalization) Maps latent codes to SRN weights [S5].
    *   Input: Embedding vector $\mathbf{z}_j \in \mathbb{R}^k$ ($k < l$).
    *   Output: SRN weights $\mathbf{w}_j \in \mathbb{R}^l$ [S5].
4.  **Ray Marcher:** A recurrent neural network (RNN) or iterative module that determines step sizes along the ray [S1].

**Algorithm Steps:**

1.  **Scene Representation Definition:**
    The scene is defined by the function:
    $$ SRN: \mathbb{R}^3 \rightarrow \mathbb{R}^n, \quad \mathbf{x} \mapsto SRN(\mathbf{x}) = \mathbf{v} $$
    where $\mathbf{x}$ is a world coordinate and $\mathbf{v}$ is the feature representation of local scene properties [S5].

2.  **Hypernetwork Mapping (Optional):**
    If generalizing across instances, map the embedding $\mathbf{z}_j$ to weights $\mathbf{w}_j$:
    $$ HN: \mathbb{R}^k \rightarrow \mathbb{R}^l, \quad \mathbf{z}_j \mapsto HN(\mathbf{z}_j) = \mathbf{w}_j $$
    The SRN is then instantiated with weights $\mathbf{w}_j$ [S5].

3.  **Ray Marching (Surface Intersection):**
    For a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$:
    *   Initialize current position $\mathbf{x}_0 = \mathbf{o}$ and step index $m=0$ [S5].
    *   Query SRN at $\mathbf{x}_m$ to get feature vector $\mathbf{v}_m = SRN(\mathbf{x}_m)$ [S5].
    *   Use the RNN (or iterative logic) to predict the next step size $\Delta t_m$ based on $\mathbf{v}_m$ [S1]. The RNN state is updated with $\mathbf{v}_m$ [S1].
    *   Update position: $\mathbf{x}_{m+1} = \mathbf{x}_m + \Delta t_m \mathbf{d}$ [S1].
    *   Repeat until the surface is intersected (e.g., when accumulated transmittance or a specific stopping criterion is met, though SRN specifically targets the *closest point of intersection* [S4, unofficial]). The sources describe this as "marching along a ray... to find the closest point of intersection" [S4, unofficial].

4.  **Color Regression:**
    *   Query SRN one final time at the regressed intersection point $\mathbf{x}_{final}$ to get $\mathbf{v}_{final}$ [S5].
    *   Map $\mathbf{v}_{final}$ to RGB color: $\mathbf{c} = F_{RGB}(\mathbf{v}_{final})$ [S5].

5.  **Rendering:**
    *   The color $\mathbf{c}$ is assigned to the corresponding pixel [S5]. Since SRN models an opaque surface, only the color at the intersection point is rendered (no volumetric alpha compositing is described in the core SRN definition, unlike NeRF) [S1, S5].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SRN(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, output_dim=256, num_layers=8):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)
        self.output_dim = output_dim

    def forward(self, x):
        return self.network(x)

class RGBRenderer(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=128, output_dim=3, num_layers=2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, v):
        return self.network(v)

class SRNRayMarcher(nn.Module):
    def __init__(self, srn, rgb_renderer, max_steps=100, max_dist=10.0):
        super().__init__()
        self.srn = srn
        self.rgb_renderer = rgb_renderer
        self.max_steps = max_steps
        self.max_dist = max_dist
        # RNN to predict step size from feature vector [S1]
        self.step_rnn = nn.LSTM(input_size=srn.output_dim, hidden_size=64, num_layers=1)

    def march(self, origin, direction):
        # origin: (..., 3), direction: (..., 3)
        t = torch.zeros(origin.shape[:-1], device=origin.device)
        h = torch.zeros(1, origin.shape[0], 64, device=origin.device)
        c = torch.zeros(1, origin.shape[0], 64, device=origin.device)
        
        for _ in range(self.max_steps):
            current_pos = origin + t.unsqueeze(-1) * direction
            v = self.srn(current_pos)
            # RNN predicts next step size based on feature vector [S1]
            step_out, (h, c) = self.step_rnn(v.unsqueeze(0), (h, c))
            delta_t = torch.exp(step_out.squeeze(0))
            t = t + delta_t
            if torch.any(t > self.max_dist):
                break
                
        # Final query at intersection [S5]
        final_pos = origin + t.unsqueeze(-1) * direction
        v_final = self.srn(final_pos)
        color = self.rgb_renderer(v_final)
        return color

def generate_rays(image_shape, camera_pose, intrinsics):
    # Standard ray generation from camera parameters [G]
    h, w = image_shape[:2]
    origins = []
    directions = []
    for y in range(h):
        for x in range(w):
            u = (x - intrinsics['cx']) / intrinsics['fx']
            v = (y - intrinsics['cy']) / intrinsics['fy']
            ray_dir = torch.tensor([u, v, 1.0])
            ray_dir = ray_dir @ camera_pose[:3, :3].T
            ray_dir = ray_dir / torch.norm(ray_dir)
            origins.append(camera_pose[:3, 3])
            directions.append(ray_dir)
    return torch.stack(origins), torch.stack(directions)

def train_srn(srn, rgb_renderer, ray_marcher, images, camera_poses, intrinsics, optimizer, num_epochs=1000):
    for epoch in range(num_epochs):
        for image, pose in zip(images, camera_poses):
            rays_o, rays_d = generate_rays(image.shape, pose, intrinsics)
            rendered_colors = []
            for i in range(rays_o.shape[0]):
                color = ray_marcher.march(rays_o[i], rays_d[i])
                rendered_colors.append(color)
            rendered_image = torch.stack(rendered_colors).reshape(image.shape)
            loss = nn.MSELoss()(rendered_image, image)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

**Parameters:**
*   $n$: Dimension of feature vector $\mathbf{v}$. Not given in the sources.
*   $l$: Dimension of SRN weights $\mathbf{w}$. Not given in the sources.
*   $k$: Dimension of embedding vector $\mathbf{z}$. Not given in the sources.
*   $w \in \mathbb{R}^l$: Weights of the SRN [S5].
*   $z_j \in \mathbb{R}^k$: Embedding vector for object instance $j$ [S5].

**Edge Cases and Pitfalls:**
*   **Smoothed Geometry:** SRN produces heavily smoothed geometry and texture, unable to reproduce fine detail [S1].
*   **Single Depth/Color:** The method is limited by selecting only a single depth and color per camera ray, making it unsuitable for transparent or multi-layered scenes [S1].
*   **Training Stability:** Requires careful initialization of the latent code $z$ if optimizing per-instance [S2, unofficial].

## Subtopics

### [Adaptively Placed Multi-Grid Scene Representation Network (APMGSRN)](11125-adaptively-placed-multi-grid-scene-representation-network-ap.md)
A variant using multiple spatially adaptive feature grids and learnable transformation matrices to migrate grid positions, avoiding octree structures while maintaining accuracy for sparse scientific data.

### [Multi-Decoder Scene Representation Network (MDSRN)](18687-multi-decoder-scene-representation-network-mdsrn.md)
A parameter-efficient ensemble that shares a single feature grid encoder among multiple member networks with separate MLP decoders, allowing for uncertainty quantification without prohibitive parameter costs.

### [SRN+Linear](21186-srn-linear.md)
A semi-supervised semantic segmentation method that extracts pre-trained features from the SRN and maps them to class probabilities using a linear transformation, enabling 3D-structure-aware predictions from unlabeled RGB data.

### Signed Surface Approximation Network (SSAN)
SSAN is a module that creates a truncated signed distance field (TSDF) from NeRFs to enable the extraction of a unique and accurate surface and appearance [S6]. It is optimized from pretrained NeRFs, harnessing the rough 3D approximation of scene geometry and useful priors such as rendered depths [S6]. SSAN is a neural network $\phi: \mathbb{R}^3 \rightarrow (\mathbb{R}, S^2, \mathbb{R}^8)$ that takes a 3D coordinate $\mathbf{x}$ as input and predicts: truncated signed distance approximation $\hat{t} \in [-0.1, 0.1]$, normal $\hat{n} \in S^2$, and 8-dimensional appearance feature $\hat{f} \in [0, 1]$ via $[\hat{t}, \hat{n}, \hat{f}] = \phi(\mathbf{x})$ [S6]. An appearance network $\eta: (\mathbb{R}^8, S^2, S^2) \rightarrow \mathbb{R}^3$ takes the outgoing features $\hat{f}$, normals $\hat{n}$, and viewing direction $\mathbf{d} \in S^2$ to produce the view-dependent RGB color $\hat{c} \in [0, 1]$ according to $\hat{c} = \eta(\hat{f}, \hat{n}, \mathbf{d})$ [S6].

## Operating characteristics
*   **Time Complexity:** Rendering requires iterative ray marching [S1]. The number of steps depends on the scene complexity and the RNN's step-size prediction [S1].
*   **Memory Complexity:** Memory usage is constant with respect to spatial resolution, determined by the size of the MLP weights ($\mathbb{R}^l$) and the hypernetwork [S1].
*   **Performance:** SRN captures low-frequency geometry and color variation but is unable to reproduce fine detail [S1]. It produces heavily smoothed geometry and texture [S1].
*   **Strengths:** Continuous representation, infinite resolution, end-to-end training from 2D images only, no depth/shape supervision needed [S5].
*   **Limitations:** Smoothed geometry, limited to opaque surfaces (single depth/color per ray), unable to capture fine details [S1].
*   **When to use:** When a continuous, smooth representation of a scene is required, and fine geometric detail is not critical. Suitable for forward-facing scenes with low-frequency variation [S1].
*   **When not to use:** For scenes requiring fine detail, transparency, or complex occlusions that require volumetric rendering [S1].

## Background
Scene Representation Networks (SRN) were introduced by Sitzmann et al. in 2019 [S4, unofficial][S5]. They are a follow-up to DeepVoxels [S1] and are similar in architecture to DeepSDF [S4, unofficial]. SRN enables the reconstruction of 3D appearance and geometry from 2D images and camera poses without depth or shape supervision [S5]. The method uses a differentiable neural renderer consisting of a differentiable ray marcher and an RGB Renderer [S5]. It has been extended to semantic segmentation (SRN+Linear) [S5] and used as a basis for other methods like SSAN [S6].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S5] Semantic Implicit Neural Scene Representations With Semi-Supervised Training, https://doi.org/10.1109/3dv50981.2020.00052, fetched 2026-10-26
[S6] NeRFMeshing: Distilling Neural Radiance Fields into Geometrically-Accurate 3D Meshes, https://doi.org/10.1109/3dv62453.2024.00093, fetched 2026-10-29
