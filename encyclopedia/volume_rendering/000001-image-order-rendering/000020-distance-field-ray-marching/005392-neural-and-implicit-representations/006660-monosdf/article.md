# MonoSDF

## Overview
MonoSDF is a neural implicit surface reconstruction framework that integrates data-driven monocular geometric priors (depth and surface normals) into the optimization of signed distance functions (SDFs) [S1]. It solves the problem of poor reconstruction quality in textureless regions and limited-view scenarios, where standard photometric consistency fails [S1]. Unlike [Manhattan-SDF](15197-manhattan-sdf.md), which relies on dense multi-view stereo depth maps and strict Manhattan world assumptions requiring semantic segmentation, MonoSDF uses general-purpose monocular estimators, removing the need for semantic labels and enabling scalability to larger, unstructured scenes [S1].
## How it works
**Inputs:** A set of $N$ posed RGB images $\{I_i\}_{i=1}^N$ with known camera poses [S1]. Pretrained monocular depth and normal estimators are used to generate initial depth maps $D_i$ and normal maps $N_i$ for each input image [S1].

**Outputs:** A neural implicit SDF field $f_\theta(\mathbf{x})$ and a color field $c_\theta(\mathbf{x})$ (or equivalent appearance representation) that reconstruct the 3D scene geometry and appearance [S1].

**Data Structures:** The scene is represented by a neural network $f_\theta$ (e.g., an MLP or multi-resolution feature grid) parameterized by $\theta$ [S1]. The network takes a 3D coordinate $\mathbf{x} \in \mathbb{R}^3$ as input and outputs a scalar SDF value $d = f_\theta(\mathbf{x})$ and a color vector $\mathbf{c} = c_\theta(\mathbf{x})$ [S1].

**Numbered Steps:**
1.  **Monocular Prior Estimation:** For each input image $I_i$, compute the predicted depth map $D_i$ and surface normal map $N_i$ using a general-purpose pretrained monocular estimator [S1].
2.  **Ray Sampling & Evaluation:** For each pixel in the input images, cast a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ into the scene [G]. Sample points along the ray [G]. Evaluate the SDF $f_\theta(\mathbf{r}(t))$ and color $c_\theta(\mathbf{r}(t))$ at sampled points [S1].
3.  **Volume Rendering:** Compute the volume rendering integral for RGB color, depth, and normal at each pixel [S1]. The rendered normal is derived from the SDF gradient and accumulated using standard alpha compositing [G].
4.  **Loss Computation:** The total loss $\mathcal{L}$ combines photometric and geometric terms [S1]: $\mathcal{L} = \mathcal{L}_{\text{rgb}} + \lambda_d \mathcal{L}_{\text{depth}} + \lambda_n \mathcal{L}_{\text{normal}}$ [G]. $\mathcal{L}_{\text{rgb}}$ is the photometric reconstruction loss between rendered RGB and input image RGB [G]. $\mathcal{L}_{\text{depth}}$ is the consistency loss between rendered depth and the monocular depth prior $D_i$ [S1]. $\mathcal{L}_{\text{normal}}$ is the consistency loss between rendered normals and the monocular normal prior $N_i$ [S1].
5.  **Optimization:** Minimize $\mathcal{L}$ with respect to network parameters $\theta$ using gradient-based optimization [S1].

**Parameters:**
*   Image resolution used for results: $384 \times 384$ pixels [S1].
*   Loss weights ($\lambda_d, \lambda_n$): Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Textureless Regions:** Standard photometric loss fails here; monocular normals provide necessary constraints [S1].
*   **Scale Ambiguity:** Monocular depth is inherently scale-ambiguous; specific scaling strategies are not detailed in the sources [G].
*   **Error Propagation:** Errors in monocular depth/normal predictions can mislead the SDF optimization, but the complementary nature of photometric and recognition cues helps mitigate this [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def train_monosdf(images, poses, monocular_estimator, sdf_network, num_epochs, near=0.1, far=10.0, num_samples=128):
    """
    Train MonoSDF using monocular geometric priors.
    """
    # Initialize optimizer [G]
    optimizer = torch.optim.Adam(sdf_network.parameters(), lr=1e-4)
    
    # Precompute monocular priors [S1]
    monocular_depths = []
    monocular_normals = []
    for img in images:
        depth, normal = monocular_estimator.predict(img)
        monocular_depths.append(depth)
        monocular_normals.append(normal)
        
    # Loss weights [G]
    lambda_d = 1.0
    lambda_n = 1.0
    
    for epoch in range(num_epochs):
        total_loss = 0.0
        for i, (img, pose) in enumerate(zip(images, poses)):
            # 1. Sample rays from image pixels [G]
            rays_o, rays_d = _generate_rays(img.shape, pose)
            
            # 2. Sample points along rays [G]
            t_vals = np.linspace(near, far, num_samples)
            points = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., None]
            
            # 3. Evaluate SDF and Color [S1]
            sdf_values = sdf_network(points)
            colors = sdf_network.get_color(points)
            
            # 4. Volume Render [G]
            rendered_rgb, rendered_depth, rendered_normal = _volume_render(points, sdf_values, colors, t_vals)
            
            # 5. Compute Losses [S1]
            loss_rgb = _mse(rendered_rgb, img)
            loss_depth = _consistency_loss(rendered_depth, monocular_depths[i])
            loss_normal = _consistency_loss(rendered_normal, monocular_normals[i])
            
            # Total Loss
            loss = loss_rgb + lambda_d * loss_depth + lambda_n * loss_normal
            
            # 6. Backpropagate [S1]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch}: Loss {total_loss / len(images)}")

def _generate_rays(image_shape, camera_pose):
    """Generate ray origins and directions for each pixel using a pinhole camera model [G]."""
    h, w, _ = image_shape
    fx, fy = w, h
    cx, cy = w / 2, h / 2
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = np.ones_like(u)
    x = (u - cx) / fx
    y = (v - cy) / fy
    rays_d = np.stack([x, y, z], axis=-1)
    rays_d = rays_d / np.linalg.norm(rays_d, axis=-1, keepdims=True)
    rays_o = np.zeros_like(rays_d)
    return rays_o, rays_d

def _volume_render(points, sdf_values, colors, t_vals):
    """Compute volume rendering integral using SDF-derived opacity [G]."""
    # Compute opacity from SDF zero-crossing using a sigmoid-based alpha function
    sigma = 1.0 / (1.0 + np.abs(sdf_values) * 10.0)
    dt = np.diff(t_vals, axis=-1)
    alpha = 1.0 - np.exp(-sigma * np.abs(dt))
    T = np.cumprod(1.0 - alpha, axis=-1)
    T = np.concatenate([np.ones_like(T[..., :1]), T], axis=-1)
    weights = alpha * T[..., :-1]
    
    rendered_rgb = np.sum(weights[..., None] * colors, axis=-2)
    rendered_depth = np.sum(weights * t_vals, axis=-1)
    # Normal is averaged using the same weights [G]
    normals = np.gradient(sdf_values, axis=-2)
    normals = normals / (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8)
    rendered_normal = np.sum(weights[..., None] * normals, axis=-2)
    return rendered_rgb, rendered_depth, rendered_normal

def _mse(pred, target):
    return np.mean((pred - target) ** 2)

def _consistency_loss(pred, target):
    return np.mean(np.abs(pred - target))
```
## Subtopics

### [MonoNeRD](17640-mononerd.md)
MonoNeRD is a monocular 3D target detection framework that models the scene as a Signed Distance Function (SDF) to achieve dense 3D geometric and occupancy representation. It distinguishes itself from standard NeRF-based detection by treating intermediate frustum representations as SDF-based NeRFs, which effectively masks out free space and reduces ambiguity in the feature volume. This approach was the first to introduce volume rendering into the monocular 3D detection (M3D) domain, demonstrating the potential for implicit reconstruction of image-based 3D perception.

## Operating characteristics
*   **Time Complexity:** Optimization is iterative and depends on the neural network size and number of sampled points per ray [G]. Monocular priors are computed once offline, reducing per-iteration cost compared to MVS [S1].
*   **Memory Complexity:** Depends on the neural network architecture (MLP or feature grid) and the number of rays sampled [G].
*   **Strengths:** Improves reconstruction quality in textureless regions; scales to larger scenes; removes need for semantic segmentation and Manhattan world assumptions [S1].
*   **Limitations:** Relies on the accuracy of pretrained monocular estimators; scale ambiguity of monocular depth [S1].
*   **When to use:** When multi-view stereo is unreliable due to textureless regions or sparse views, and semantic segmentation is unavailable [S1].
*   **When not to use:** When high-precision metric depth is required without scale ambiguity, or when monocular priors are known to be inaccurate for the specific scene type [G].

## Background
MonoSDF was introduced in the paper "MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction" published at NeurIPS 2022 [S1]. It addresses limitations of previous works like Manhattan-SDF, which required dense MVS depth and semantic segmentation [S1]. The method leverages the complementary nature of photometric consistency and monocular recognition cues [S1].

## Sources
[S1] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
[S2] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
