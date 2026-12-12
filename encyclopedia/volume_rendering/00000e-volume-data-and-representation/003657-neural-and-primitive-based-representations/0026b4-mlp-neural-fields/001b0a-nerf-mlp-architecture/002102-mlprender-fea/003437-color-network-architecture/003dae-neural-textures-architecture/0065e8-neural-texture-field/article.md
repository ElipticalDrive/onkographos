# Neural Texture Field

Also called: Continuous Texture Representation, Function Space Texture, Texture Field

## Overview
A Neural Texture Field is a continuous texture representation that maps any 3D point to a color value using a neural network parameterized by $\theta$, independent of shape discretization and UV parameterization [S1]. It solves the problem of high-frequency texture reconstruction and generation for 3D objects by avoiding the resolution limits of voxel grids and the topology constraints of UV-mapped meshes [S1]. Unlike [Neural Textures Architecture](9534-neural-textures-architecture.md), which separates models for RGB and transparency per mesh, the Neural Texture Field learns a single continuous function conditioned on a shape embedding and a latent code to predict RGB color directly in 3D space [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D shape (typically a triangular mesh), optionally a 2D image of the object, and a latent code $z$ (for generative models) [S1].
*   **Outputs:** A 3-dimensional color value $c \in \mathbb{R}^3$ (RGB) for any queried 3D point $p$ [S1].

**Data Structures:**
1.  **Shape Embedding ($s$):** A fixed-dimensional vector representing the 3D shape, encoded via a PointNet-based encoder [S1].
2.  **Latent Code ($z$):** A fixed-dimensional vector encoding viewpoint-invariant appearance information for conditional models, or sampled from a Gaussian distribution for unconditional/generative models [S1].
3.  **Texture Field ($t_\theta$):** A fully connected ResNet architecture [S1].
    *   **Input Layer:** Concatenation of point position $p \in \mathbb{R}^3$, shape embedding $s$, and latent code $z$ [S1].
    *   **Hidden Layers:** $L$ ResNet blocks with fully connected layers [S1].
    *   **Output Layer:** A final fully connected layer mapping the 128-dimensional feature vector to $\mathbb{R}^3$ [S1].

**Numbered Steps:**
1.  **Shape Encoding:** Uniformly sample points from the input 3D mesh surface to form a point cloud [S1]. Pass the point cloud through a PointNet-based encoder consisting of 5 ResNet blocks with max pooling layers [S1]. The output is the shape embedding $s$ [S1].
2.  **Image Encoding:** If a 2D image is provided, encode it into a latent code $z$ using a pre-trained ResNet-18 architecture [S1]. If no image is provided, sample $z$ from a standard Gaussian distribution [S1].
3.  **Rendering for Training:** Render a depth map $D$ and a corresponding color image $X$ from an arbitrary viewpoint [S1]. Identify pixels $u_i$ with finite depth values $d_i$ [S1]. The number of such foreground pixels is $N$ [S1].
4.  **3D Point Unprojection:** For each pixel $i \in \{1, \dots, N\}$, compute the 3D position $p_i$ using camera intrinsics $K$, extrinsics $(R, t)$, depth $d_i$, and homogeneous pixel coordinates $u_i$:
    $$ p_i = d_i R K^{-1} u_i + t $$
    [S1]
5.  **Color Prediction:** For each 3D point $p_i$, predict the color $\hat{c}_i$ by passing the concatenated inputs through the Texture Field network $t_\theta$:
    $$ \hat{c}_i = t_\theta(p_i, s, z) $$
    [S1]
    The network processes inputs by concatenating $p_i$, $s$, and $z$, passing through an initial fully connected layer, iterating through $L$ ResNet blocks where $s$ and $z$ are concatenated, passed through a fully connected network, and added to the point features, and finally mapping the 128-dimensional feature vector to $\mathbb{R}^3$ [S1].
6.  **Loss Minimization:** Minimize the reconstruction loss between the predicted colors $\hat{c}_i$ and the ground truth colors $c_i$ from the rendered image $X$ [S1].

**Parameters:**
*   **$L$ (Number of ResNet blocks):** 6 for single image texture reconstruction; 4 for generative models (GAN/VAE) [S1].
*   **Feature Dimension:** The feature vector before the final output layer is 128-dimensional [S1].
*   **Optimizer:** Adam with learning rate $10^{-4}$ for supervised and VAE models; RMSProp with learning rate $10^{-4}$ for GAN [S1].
*   **Point Sampling:** 2048 points per mesh for shape encoding [S1].

**Edge Cases and Pitfalls:**
*   **Ill-posed Generation:** Texture generation is ill-posed without constraints [S1]. Conditioning on the shape embedding $s$ is critical to guide predictions toward the object surface and exploit geometric context (e.g., surface discontinuities) [S1].
*   **Unconstrained Regions:** Predictions far from the shape are meaningless as they are unconstrained by observations [S1]. In practice, the network learns to output white outside the shape and gray inside [S1].
*   **Topology Independence:** Unlike mesh-based approaches, this method does not require UV mapping or predefined template meshes, making it robust to varying topologies [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class TextureFieldResNetBlock(nn.Module):
    """Single ResNet block for the Texture Field. Injects shape embedding s and latent code z."""
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.inject_fc = nn.Linear(dim * 2, dim) # Projects concatenated s, z to dim
        self.relu = nn.ReLU()

    def forward(self, x, s, z):
        # x: (N, dim), s: (1, dim), z: (1, dim)
        residual = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        # Inject conditions: concatenate s and z, pass through FC, add to features
        s_exp = s.expand(x.size(0), -1)
        z_exp = z.expand(x.size(0), -1)
        cond = torch.cat([s_exp, z_exp], dim=1)
        cond_proj = self.relu(self.inject_fc(cond))
        return self.relu(out + cond_proj + residual)

class TextureField(nn.Module):
    def __init__(self, L=6, dim=128):
        super().__init__()
        self.input_fc = nn.Linear(3 + dim * 2, dim) # p(3) + s + z
        self.blocks = nn.ModuleList([TextureFieldResNetBlock(dim) for _ in range(L)])
        self.output_fc = nn.Linear(dim, 3)
        self.relu = nn.ReLU()

    def forward(self, p, s, z):
        # p: (N, 3), s: (1, dim), z: (1, dim)
        s_exp = s.expand(p.size(0), -1)
        z_exp = z.expand(p.size(0), -1)
        x = torch.cat([p, s_exp, z_exp], dim=1)
        x = self.relu(self.input_fc(x))
        for block in self.blocks:
            x = block(x, s, z)
        return self.output_fc(x)

def uniform_sample_surface(verts, faces, num_samples):
    """Standard uniform surface sampling: samples random barycentric coordinates on mesh faces."""
    # Returns (num_samples, 3) point cloud
    pass # Standard geometry operation

def render_depth_and_color(verts, faces, colors, K, R, t):
    """Standard rasterization: projects mesh to image plane, outputs depth D and color X."""
    # Returns D: (H, W), X: (H, W, 3)
    pass # Standard graphics operation

def train_step(mesh_verts, mesh_faces, mesh_colors, image, K, R, t, model, shape_enc, img_enc):
    # 1. Shape Encoding
    points = uniform_sample_surface(mesh_verts, mesh_faces, 2048)
    s = shape_enc(points) # (1, dim)

    # 2. Image Encoding
    z = img_enc(image) # (1, dim)

    # 3. Rendering
    D, X = render_depth_and_color(mesh_verts, mesh_faces, mesh_colors, K, R, t)
    valid_mask = D > 0
    u_indices = torch.where(valid_mask)
    N = valid_mask.sum()

    # 4. Unprojection
    u_homo = torch.stack([u_indices[1], u_indices[0], torch.ones_like(u_indices[0])], dim=1).float() # (N, 3)
    d_i = D[valid_mask].float() # (N,)
    K_inv = torch.inverse(K)
    # p_i = d_i * R * K^-1 * u_i + t
    K_inv_u = torch.matmul(K_inv, u_homo.T) # (3, N)
    R_K_inv_u = torch.matmul(R, K_inv_u) # (3, N)
    p_i = (d_i.unsqueeze(0) * R_K_inv_u).T + t # (N, 3)

    # 5. Prediction
    c_pred = model(p_i, s, z) # (N, 3)

    # 6. Loss
    c_gt = X[valid_mask] # (N, 3)
    loss = torch.nn.functional.mse_loss(c_pred, c_gt)
    return loss
```

## Operating characteristics
*   **Time Complexity:** Training time depends on the number of pixels $N$ rendered per step and the depth of the ResNet ($L$) [S1]. Inference involves a forward pass through the network for each point [S1].
*   **Memory Complexity:** Memory usage is dominated by the neural network parameters and the storage of the shape embedding $s$ [S1]. It does not require storing a voxel grid or UV atlas, making it memory-efficient for high-frequency details compared to $64^3$ voxel grids [S1].
*   **Performance:** Capable of representing high-frequency texture details that voxel-based methods (limited to $32^3$ or $64^3$) cannot capture [S1].
*   **Strengths:** Independent of shape topology; no UV mapping required; continuous representation allows arbitrary resolution; blends with deep learning techniques [S1].
*   **Limitations:** Predictions far from the shape surface are unconstrained and meaningless; requires a 3D shape mesh as input; training requires rendering depth maps and unprojecting pixels [S1].
*   **When to use:** Single-image texture reconstruction of 3D objects; generative modeling of 3D object textures [S1].
*   **When not to use:** When the 3D shape is unknown or unavailable; when UV-mapped textures are required for compatibility with legacy pipelines [S1].

## Background
The Neural Texture Field was introduced in "Texture Fields: Learning Texture Representations in Function Space" by the Autonomous Vision Group at the Max Planck Institute for Intelligent Systems and University of Tübingen, along with ETAS GmbH, Bosch Group [S1]. The paper was published in October 2019 (ICCV 2019) [S1]. It addresses the limitations of previous texture representations, such as the low resolution of voxel-based methods and the topological constraints of UV-mapped mesh approaches [S1]. The method builds on PointNet for shape encoding and ResNet architectures for feature extraction and regression [S1].

## Sources
[S1] Texture Fields: Learning Texture Representations in Function Space, https://doi.org/10.1109/iccv.2019.00463, fetched 2026-10-26
