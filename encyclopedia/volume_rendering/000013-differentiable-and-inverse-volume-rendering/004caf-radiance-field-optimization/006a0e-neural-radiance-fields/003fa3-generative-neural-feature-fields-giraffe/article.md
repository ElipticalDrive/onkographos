# Generative Neural Feature Fields (GIRAFFE)

Also called: GIRAFFE Object Representation, Neural Feature Fields

## Overview
Generative Neural Feature Fields (GIRAFFE) is a scene representation framework that models individual objects within a scene using separate, compositional neural feature fields, enabling disentangled control over pose, shape, and appearance [S1, S2]. Unlike its siblings [NeRF](1185-nerf-neural-radiance-fields.md) and [GRAF](8539-graf.md), which represent the entire scene with a single monolithic model, GIRAFFE assigns each object its own MLP that outputs a scalar density and a deep feature vector, composing the final scene via a density-weighted sum [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of object-specific latent codes $\mathbf{z}_s$ (shape) and $\mathbf{z}_a$ (appearance), sampled from a standard normal distribution $\mathcal{N}(0, I)$ [S2]. Object transformation parameters $\mathbf{T} = \{\mathbf{s}, \mathbf{t}, \mathbf{R}\}$, where $\mathbf{s} \in \mathbb{R}^3$ is scale, $\mathbf{t} \in \mathbb{R}^3$ is translation, and $\mathbf{R} \in SO(3)$ is rotation [S2]. A 3D query point $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S2].
*   **Outputs:** A rendered 2D image [S1]. Internally, each object field outputs a scalar density $\sigma \in \mathbb{R}^+$ and a feature vector $\mathbf{f} \in \mathbb{R}^{M_f}$ [S2].

**Data Structures:**
*   **Object Field MLP ($h_\theta$):** A shared architecture and weights across all objects [S1]. It maps encoded inputs to $(\sigma, \mathbf{f})$ [S2].
*   **Latent Codes:** $\mathbf{z}_s \in \mathbb{R}^{M_s}, \mathbf{z}_a \in \mathbb{R}^{M_a}$ [S2].
*   **Transformation Parameters:** $\mathbf{T}$ containing $\mathbf{s}, \mathbf{t}, \mathbf{R}$ [S2].
*   **Upsampling CNN:** A 2D convolutional network that upsamples the rendered feature map to image resolution [S1].
*   **Discriminator:** A 2D CNN discriminator for adversarial training [S1].

**Positional Encoding:**
Input components $t$ (from $\mathbf{x}$ or $\mathbf{d}$) are mapped to higher-dimensional features using positional encoding with $L$ frequency octaves [S2]:
$$
\gamma(t, L) = (\sin(2^0 t\pi), \cos(2^0 t\pi), \dots, \sin(2^L t\pi), \cos(2^L t\pi))
$$
This is applied element-wise to each component of $\mathbf{x}$ and $\mathbf{d}$ [S2].

**Algorithm Steps:**
1.  **Object Transformation:** For each object $k$, transform the query point $\mathbf{x}$ from object space to scene space using the affine transformation $\mathbf{T}$ [S2]:
    $$
    k(\mathbf{x}) = \mathbf{R} \cdot \begin{bmatrix} s_1 & 0 & 0 \\ 0 & s_2 & 0 \\ 0 & 0 & s_3 \end{bmatrix} \cdot \mathbf{x} + \mathbf{t}
    $$
    The source contains a typographical repetition of $s_3$ in the diagonal matrix [S2]. Standard 3D implementation uses a $3 \times 3$ scaling matrix $\text{diag}(s_1, s_2, s_3)$.
2.  **Feature Field Evaluation:** For each object, evaluate its specific MLP $h_\theta$ using the transformed point $k(\mathbf{x})$, direction $\mathbf{d}$, and object-specific latent codes $\mathbf{z}_s, \mathbf{z}_a$ [S1, S2]:
    $$
    (\sigma_k, \mathbf{f}_k) = h_\theta(\gamma(k(\mathbf{x})), \gamma(\mathbf{d}), \mathbf{z}_s, \mathbf{z}_a)
    $$
    where $M_f$ is the dimensionality of the feature vector $\mathbf{f}$ [S2].
3.  **Scene Composition:** Compose the scene's volume feature field by performing a density-weighted sum of the features from all objects [S1]. This is typically done during volume rendering by accumulating density-weighted features along the ray, similar to the standard emission-absorption model but accumulating $\mathbf{f}$ instead of $\mathbf{c}$ [S1].
    $$
    \hat{\mathbf{F}}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{f}_i
    $$
    where $\hat{\mathbf{F}}$ is the accumulated feature vector for ray $\mathbf{r}$, and $T_i$ is the transmittance [S1, S2].
4.  **Image Synthesis:** Render a small 2D feature map from the 3D volume feature field using volume rendering [S1]. Feed this 2D feature map into an upsampling CNN to produce the final image [S1].
5.  **Adversarial Training:** Train the model using adversarial loss [S1]. The synthesized image is compared against real images using a 2D CNN discriminator [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def positional_encoding(t, L):
    """
    Applies positional encoding element-wise to input t.
    t: tensor of shape (..., 1)
    L: number of frequency octaves
    Returns: tensor of shape (..., 2*L)
    """
    freq_bands = 2.0 ** torch.arange(L, device=t.device).float()
    return torch.cat([torch.sin(freq_bands * t * torch.pi), torch.cos(freq_bands * t * torch.pi)], dim=-1)

class ObjectFieldMLP(nn.Module):
    """
    The neural feature field MLP h_theta.
    Shared architecture and weights across objects.
    """
    def __init__(self, dim_x, dim_d, dim_s, dim_a, dim_f):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_x + dim_d + dim_s + dim_a, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1 + dim_f)
        )
    def forward(self, gamma_x, gamma_d, z_s, z_a):
        x = torch.cat([gamma_x, gamma_d, z_s, z_a], dim=-1)
        out = self.net(x)
        return torch.relu(out[:, 0:1]), out[:, 1:]

class GIRAFFE:
    def __init__(self, num_objects, dim_f, dim_s, dim_a, octaves_x, octaves_d):
        self.num_objects = num_objects
        self.dim_f = dim_f
        self.octaves_x = octaves_x
        self.octaves_d = octaves_d
        # Shared MLP across all objects
        self.object_field = ObjectFieldMLP(2*octaves_x, 2*octaves_d, dim_s, dim_a, dim_f)
        # Upsampling CNN
        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(dim_f, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh()
        )
        # Discriminator
        self.discriminator = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 4, 1, 0), nn.Sigmoid()
        )

    def transform_to_object_space(self, x_scene, s, t, R):
        """
        Transforms point x from scene space to object space.
        Inverse of k(x) = R * diag(s) * x + t.
        x_scene: (N, 3), s: (3,), t: (3,), R: (3, 3)
        """
        # Source [S2] defines object-to-scene transform; we invert it for querying.
        S_inv = torch.diag(1.0 / s)
        R_inv = R.t() # Rotation matrices are orthogonal
        return torch.matmul(torch.matmul(R_inv, S_inv), (x_scene - t).t()).t()

    def render(self, ray_origins, ray_directions, object_params, z_s, z_a, num_samples):
        """
        ray_origins: (H, W, 3), ray_directions: (H, W, 3)
        object_params: list of dicts with 's', 't', 'R'
        z_s: (num_objects, dim_s), z_a: (num_objects, dim_a)
        """
        H, W = ray_origins.shape[:2]
        ray_origins_flat = ray_origins.reshape(-1, 3)
        ray_directions_flat = ray_directions.reshape(-1, 3)
        num_rays = ray_origins_flat.shape[0]

        # Sample points along rays [G]
        t_vals = torch.linspace(0, 1, num_samples, device=ray_origins.device)
        x_samples = ray_origins_flat[:, None, :] + ray_directions_flat[:, None, :] * t_vals[None, :, None]

        # Initialize accumulation [G]
        total_feature = torch.zeros(num_rays, self.dim_f, device=ray_origins.device)
        transmittance = torch.ones(num_rays, device=ray_origins.device)

        # Volume rendering loop: query all objects at each sample point [G]
        for i in range(num_samples):
            x_i = x_samples[:, i, :]
            delta_t = t_vals[1] - t_vals[0]
            
            # Pre-compute direction encoding once per ray
            gamma_d = torch.cat([positional_encoding(ray_directions_flat[:, j:j+1], self.octaves_d) for j in range(3)], dim=-1)
            
            for obj_idx, obj in enumerate(object_params):
                # Transform scene point to object space
                x_obj = self.transform_to_object_space(x_i, obj['s'], obj['t'], obj['R'])
                
                # Positional encoding for object space coordinates
                gamma_x = torch.cat([positional_encoding(x_obj[:, j:j+1], self.octaves_x) for j in range(3)], dim=-1)
                
                # Get latent codes for this object
                z_s_obj = z_s[obj_idx:obj_idx+1].expand(num_rays, -1)
                z_a_obj = z_a[obj_idx:obj_idx+1].expand(num_rays, -1)
                
                # Evaluate MLP
                sigma, f = self.object_field(gamma_x, gamma_d, z_s_obj, z_a_obj)
                
                # Volume rendering step
                alpha = 1.0 - torch.exp(-sigma * delta_t)
                weight = transmittance[:, None] * alpha
                total_feature += weight * f
                transmittance *= (1.0 - alpha).mean(dim=1)
                
                # Early exit if ray is fully opaque [G]
                if torch.all(transmittance < 1e-5):
                    break

        # Reshape to feature map (H, W, dim_f)
        feature_map = total_feature.reshape(H, W, self.dim_f).permute(2, 0, 1)

        # Upsample to image
        image = self.upsampler(feature_map)
        image = image.permute(1, 2, 0)

        return image

    def compute_loss(self, pred_image, real_image):
        l1_loss = nn.functional.l1_loss(pred_image, real_image)
        pred_disc = self.discriminator(pred_image.permute(0, 3, 1, 2))
        real_disc = self.discriminator(real_image.permute(0, 3, 1, 2))
        adv_loss = nn.functional.binary_cross_entropy(pred_disc, torch.ones_like(pred_disc)) + \
                   nn.functional.binary_cross_entropy(real_disc, torch.zeros_like(real_disc))
        return l1_loss + adv_loss
```

## Operating characteristics
*   **Performance:** GIRAFFE enables disentangled control over scene elements, allowing for fine-grained manipulation of pose, shape, and appearance [S1]. This comes at the cost of increased model complexity compared to single-NeRF approaches, as each object requires its own set of parameters and latent codes [S2].
*   **Strengths:** Disentangled representation, compositional scene modeling, and generative capabilities [S1, S2].
*   **Limitations:** Requires explicit object segmentation or detection to assign latent codes and transformations to objects, which is not inherent to the method [S1, S2].

## Background
GIRAFFE was introduced as an extension of GRAF (Generative RADiance Fields) [S1]. While GRAF represents the entire scene with a single generative model, GIRAFFE assigns each object its own neural feature field, allowing for compositional scene modeling [S1, S2]. The framework builds on the differentiable volume rendering principles established in prior radiance field optimization methods [44-radiance-field-optimization.md].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] GIRAFFE: Representing Scenes as Compositional Generative Neural Feature Fields, https://github.com/chaerinkong/paper-reviews/issues/63, fetched 2026-10-28
