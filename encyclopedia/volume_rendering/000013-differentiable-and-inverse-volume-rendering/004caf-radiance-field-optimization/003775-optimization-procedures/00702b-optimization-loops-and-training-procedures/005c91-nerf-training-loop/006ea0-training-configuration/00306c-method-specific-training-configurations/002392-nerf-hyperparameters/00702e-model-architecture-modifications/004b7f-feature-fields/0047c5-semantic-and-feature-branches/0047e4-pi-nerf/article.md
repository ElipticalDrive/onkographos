# PI-NeRF

Also called: Partial-Invertible Neural Radiance Fields

## Overview
PI-NeRF is a framework that integrates NeRF with invertible neural networks (INN) to directly output the 6-DoF pose of a given image without pose initialization or iterative optimization, solving the inverse problem of view synthesis [S1]. It differs from existing NeRF-based pose estimation methods (like iNeRF and pNeRF) by directly outputting the pose without iterative optimization or initial pose, whereas existing methods rely on synthesizing images from a number of poses or iterative optimization, which is time-consuming and sensitive to initial poses [S1].

## How it works
PI-NeRF modifies the standard NeRF architecture to predict high-dimensional feature vectors instead of RGB colors, then uses an Invertible Neural Network Module (INM) to map between these ray features and pixel features [S1]. This allows the recovery of ray representations from an input image, which are then used to compute the camera pose via a Perspective-n-Point (PnP) algorithm [S1].

### Inputs and Outputs
- **Inputs**: A single RGB image $I$ with unknown 6-DoF pose; a pre-trained NeRF model representing the scene [S1].
- **Outputs**: The 6-DoF camera pose (rotation $\mathbf{R}$ and translation $\mathbf{t}$) relative to the scene [S1].

### Data Structures
1. **NeRF-Feat**: A modified NeRF MLP $F_\Theta$ that maps a 3D point $\mathbf{x}$ and view direction $\mathbf{d}$ to a high-dimensional feature vector $\mathbf{f} \in \mathbb{R}^D$ instead of density $\sigma$ and color $\mathbf{c}$ [S1].
2. **Invertible Neural Network Module (INM)**: Consists of two Invertible Neural Networks (INNs) operating in forward and reverse directions [S1].
    - **Forward Path**: Inputs are the ray feature $\mathbf{f}_{ray}$ and a ray representation $\mathbf{r}_{rep}$; outputs a pixel feature $\mathbf{f}_{pix}$ [S1].
    - **Reverse Path**: Inputs are the pixel feature $\mathbf{f}_{pix}$; outputs the ray feature $\mathbf{f}_{ray}$ and ray representation $\mathbf{r}_{rep}$ [S1].
3. **ResUNet**: A convolutional neural network used as an image encoder to extract pixel features from the input image [S1].

### Steps
1. **NeRF-Feat Construction**: Modify the standard NeRF to output a high-dimensional feature vector $\mathbf{f}$ at each sample point along a ray [S1]. The volume rendering equation aggregates these features along the ray $\mathbf{r}$ with $K$ sample points:
    $$
    \mathbf{f}_{ray}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}_k \alpha(\sigma(\mathbf{x}_k)\delta_k) \mathbf{f}(\mathbf{x}_k)
    $$
    where $\hat{T}_k = \exp(-\sum_{j=1}^{k-1} \sigma(\mathbf{x}_j)\delta_j)$ is the accumulated transmittance, $\alpha(\cdot)$ is the opacity function, and $\mathbf{f}(\mathbf{x}_k)$ is the feature vector predicted by the NeRF-Feat MLP at sample point $\mathbf{x}_k$ [S1].
2. **INM Design**: Design the INM to establish a bijective mapping between the ray feature $\mathbf{f}_{ray}$ (plus ray representation $\mathbf{r}_{rep}$) and the pixel feature $\mathbf{f}_{pix}$ [S1].
3. **Training Phase**:
    - **Forward Pass**: For a training image with known pose, render $\mathbf{f}_{ray}$ using NeRF-Feat [S1]. Pass $\mathbf{f}_{ray}$ and $\mathbf{r}_{rep}$ through the forward path of INM to get $\mathbf{f}_{pix}^{rendered}$ [S1].
    - **Image Encoding**: Use ResUNet to extract pixel features $\mathbf{f}_{pix}^{gt}$ from the input image [S1].
    - **Loss Computation**: Compute the Barlow Twins (BT) loss between $\mathbf{f}_{pix}^{rendered}$ and $\mathbf{f}_{pix}^{gt}$ [S1]. This loss encourages the INM's forward path to produce pixel features consistent with the image encoder's output [S1].
    - **Reverse Path Learning**: By minimizing the BT loss, the network learns that feeding $\mathbf{f}_{pix}^{gt}$ into the reverse path of INM will recover the correct $\mathbf{f}_{ray}$ and $\mathbf{r}_{rep}$ [S1]. The ResUNet is trained to generate features suitable for this reverse mapping [S1].
4. **Inference Phase**:
    - **Feature Extraction**: Use the trained ResUNet to extract a feature map from the observed image $I$ [S1].
    - **Sampling**: Sample a set of pixel features $\mathbf{f}_{pix}$ from the feature map [S1].
    - **Inverse Mapping**: Feed $\mathbf{f}_{pix}$ into the reverse path of the trained INM to recover the corresponding ray features $\mathbf{f}_{ray}$ and ray representations $\mathbf{r}_{rep}$ [S1].
    - **Pose Estimation**: Use the recovered ray representations $\mathbf{r}_{rep}$ to calculate the camera pose using a Perspective-n-Point (PnP) algorithm [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class NeRFFeat(nn.Module):
    """Modified NeRF that outputs high-dimensional features [S1]."""
    def __init__(self, feature_dim=256):
        super().__init__()
        # MLP mapping (x, d) -> (sigma, f) [S1]
        self.mlp = nn.Sequential(
            nn.Linear(6, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1 + feature_dim) # 1 for sigma, rest for f
        )
    def forward(self, x, d):
        out = self.mlp(torch.cat([x, d], dim=-1))
        return out[:, :1], out[:, 1:]

class InvertibleNetwork(nn.Module):
    """Standard INN architecture for forward/reverse mapping [G]."""
    def __init__(self):
        super().__init__()
        # Coupling layers, permutations, etc. [G]
        pass
    def forward(self, f_ray, r_rep):
        # Maps ray feature and ray representation to pixel feature [S1]
        return self._forward_net(torch.cat([f_ray, r_rep], dim=-1))
    def reverse(self, f_pix):
        # Maps pixel feature back to ray feature and ray representation [S1]
        return self._reverse_net(f_pix)

class ResUNet(nn.Module):
    """Image encoder to extract pixel features [S1]."""
    def __init__(self):
        super().__init__()
        # Standard ResUNet encoder [S1]
        pass
    def forward(self, image):
        return self.encoder(image)

def volume_render_features(sigma, f, dists):
    """Computes accumulated transmittance and weighted feature sum [S1]."""
    alpha = 1.0 - torch.exp(-sigma * dists)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=0)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    return torch.sum(T * alpha * f, dim=0)

def barlow_twins_loss(rep_a, rep_b):
    """Standard Barlow Twins loss implementation [G]."""
    pass

def solve_pnp(points_2d, points_3d):
    """Standard Perspective-n-Point solver [G]."""
    pass

def generate_rays_from_pose(pose, intrinsics):
    """Standard ray generation from camera pose and intrinsics [G]."""
    pass

def sample_points_along_rays(rays_o, rays_d, num_samples=80):
    """Standard stratified sampling along rays [G]."""
    pass

def train_step(neRF_Feat, INM, ResUNet, image, known_pose, intrinsics):
    # 1. Generate rays and sample points [G]
    rays_o, rays_d = generate_rays_from_pose(known_pose, intrinsics)
    x, d, dists = sample_points_along_rays(rays_o, rays_d)
    # 2. NeRF-Feat forward pass [S1]
    sigma, f_ray_samples = neRF_Feat(x, d)
    # 3. Volume render to get ray feature [S1]
    f_ray = volume_render_features(sigma, f_ray_samples, dists)
    # 4. Ray representation (e.g., ray direction/origin info) [G]
    r_rep = torch.cat([rays_o, rays_d], dim=-1)
    # 5. INM forward path [S1]
    f_pix_rendered = INM.forward(f_ray, r_rep)
    # 6. ResUNet feature extraction [S1]
    f_pix_gt = ResUNet(image)
    # 7. Loss computation [S1]
    loss = barlow_twins_loss(f_pix_rendered, f_pix_gt)
    loss.backward()
    return loss

def infer_pose(neRF_Feat, INM, ResUNet, image, intrinsics):
    # 1. Extract pixel features [S1]
    f_pix_map = ResUNet(image)
    # 2. Sample features from feature map [S1]
    f_pix_samples, pixel_coords = sample_features_from_map(f_pix_map)
    # 3. INM reverse path to recover ray representations [S1]
    f_ray_samples, r_rep_samples = INM.reverse(f_pix_samples)
    # 4. PnP pose estimation [S1]
    R, t = solve_pnp(pixel_coords, r_rep_samples)
    return R, t
```

### Parameters and Typical Values
- **Feature Dimension ($D$)**: Not explicitly given, but described as "high-dimensional" [S1].
- **Loss Function**: Barlow Twins (BT) loss [S1].
- **Image Encoder**: ResUNet [S1].
- **Pose Solver**: Perspective-n-Point (PnP) algorithm [S1].

### Edge Cases and Pitfalls
- **Degenerate Input**: Not given in the sources.
- **Precision**: Not given in the sources.
- **Scene Coverage**: Not given in the sources.

## Operating characteristics
- **Speed**: PI-NeRF is two orders of magnitude faster than existing NeRF-based methods (e.g., pNeRF takes more than 5 seconds, iNeRF is slower) [S1]. It does not require iterative optimization or initial pose estimation, enabling direct pose calculation [S1].
- **Accuracy**: Maintains competitive accuracy compared to iterative methods, and outperforms NeRF-free absolute pose regression methods by a large margin [S1].

## Background
PI-NeRF was proposed by Zhihao Li, Kexue Fu, Haoran Wang, and Manning Wang in 2023 [S1]. It addresses the limitations of existing NeRF-based pose estimation methods, which rely on synthesizing images from a number of poses or iterative optimization, making them time-consuming and sensitive to initial poses [S1]. The method integrates NeRF with invertible neural networks (INN) to solve the inverse problem of view synthesis, allowing for direct pose estimation from a single image [S1].

## Sources
[S1] PI-NeRF: A Partial-Invertible Neural Radiance Fields for Pose Estimation, https://doi.org/10.1145/3581783.3612590, fetched 2026-11-08
