# SAMURAI

Also called: Joint optimization of shape, BRDF, cameras, and illuminations, Shape and Material from Unconstrained Real-World Arbitrary Image Collections

## Overview
SAMURAI is a joint optimization framework that estimates 3D shape, BRDF material properties, per-image illumination, camera poses, and camera intrinsics from unconstrained in-the-wild image collections with varying backgrounds and illuminations [S1]. It distinguishes itself from sibling methods like [UrbanIR](16200-urbanir.md) and [See-NeRF](18115-see-nerf.md) by explicitly decomposing radiance into BRDF and illumination components without requiring perfect camera poses, segmentation masks, or controlled lighting conditions [S1]. Unlike [REF2-NeRF](18124-ref2-nerf.md) which focuses on reflections, SAMURAI handles arbitrary illumination variations by learning latent illumination vectors per image [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A collection of $q$ object images $C_j \in \mathbb{R}^{s_j \times 3}$ with varying resolutions, backgrounds, and illuminations [S1].
*   **Input:** Rough camera pose quadrants annotated with 3 binary questions: Left vs. Right, Above vs. Below, Front vs. Back [S1].
*   **Input:** Automatically estimated foreground segmentation masks $M_j \in \{0, 1\}^{s \times 1}$ using U2-Net, which may be imperfect/noisy [S1].
*   **Output:** A 3D neural volume representing shape, BRDF, and density; per-image latent illumination vectors; and optimized camera parameters [S1].
*   **Output:** Explicit meshes with BRDF texture extracted from the learned neural volume [S1].

**Data Structures and Layout**
*   **Neural Volume:** Defined in global coordinates [S1]. At each point $x \in \mathbb{R}^3$, the network outputs:
    *   BRDF parameters $b \in \mathbb{R}^5$ for the Cook-Torrance model: base color $bc \in \mathbb{R}^3$, metallic $bm \in \mathbb{R}^1$, roughness $br \in \mathbb{R}$ [S1].
    *   Unit-length surface normal $n \in \mathbb{R}^3$ [S1].
    *   Volume density $\sigma \in \mathbb{R}$ [S1].
*   **Per-Image Illumination:** Latent vectors $z_{jl} \in \mathbb{R}^{128}$ for each image $j$ [S1].
*   **Camera Parameters:** 'Look-at' parameterization stored as offsets to initial parameters:
    *   3D look-at vector $r_j \in \mathbb{R}^3$ [S1].
    *   Scalar up rotation $u_j \in \mathbb{R}[-\pi, \pi]$ [S1].
    *   3D camera position $t_j \in \mathbb{R}^3$ [S1].
    *   Focal length $f_j \in \mathbb{R}$, stored as compressed offset $\hat{f}_j = f_j / h$ where $h$ is image height in pixels [S1].
*   **Network Architecture:**
    *   **Fine/Decomposition Network:** MLP with 8 layers of 128 features. No coarse network is used [S1].
    *   **Density Output:** Layer with 1 feature output [S1].
    *   **Radiance Output:** MLP with a hidden layer for view/appearance conditioned radiance [S1].
    *   **BRDF Decoder:** Compresses main network features to 16 features, then expands to BRDF parameters ($bc, bm, br$) [S1].

**Numbered Steps**

1.  **Initialization:**
    *   Initialize camera poses based on the annotated quadrants and an initial Field of View of 53.13 degrees [S1].
    *   Initialize Fourier embedding frequencies with logarithmic spacing, adding Gaussian distributed noise as offsets to prevent axis-aligned artifacts [S1].
    *   Initialize the BRDF decoder and main network weights [S1].

2.  **Ray Sampling and Bounds:**
    *   For each image $j$, define the sampling range based on the camera distance to the origin $|o|$ [S1].
    *   Calculate Near Bound: $|o| - v$ and Far Bound: $|o| + v$, where $v$ is the sampling radius with a diameter of 1 [S1].
    *   Sample 128 points along the ray in fixed steps within these bounds [S1].

3.  **Camera Multiplex Optimization:**
    *   For each image, optimize 4 randomly jittered camera poses around the quadrant center [S1].
    *   Compute the mask reconstruction loss $L_{Mask_{ij}}$ for each camera $i$ in the multiplex for image $j$ [S1].
    *   Calculate multiplex weights $S_j$ using a memory bank and momentum across batches to ensure stability:
        $$ S_{ji} = \text{softmax}_i(-\lambda_s \cdot L_{Mask_{ij}}) $$
        where $S_j \in \mathbb{R}^4$ and $\lambda_s$ is a scalar gradually increased during optimization [S1].
    *   Dynamically re-weigh the network loss for image $j$:
        $$ L_{Network_j} = \sum_i S_{ji} \cdot L_{Network_{ij}} $$
        [S1].

4.  **Posterior Scaling of Input Images:**
    *   Maintain a circular buffer of ~1000 elements containing recent mask and rendered image losses [S1].
    *   Calculate the mean $\mu_l$ and standard deviation $\sigma_l$ of losses from the buffer [S1].
    *   Calculate the posterior scaling factor $sp_j$ for image $j$:
        $$ sp_j = \max\left(\tanh\left(\frac{\mu_l - (L_{Mask_j} + L_{Image_j})}{\sigma_l}\right) + 1, 1\right) $$
        [S1].
    *   Apply scaling to the network loss:
        $$ L_{Network_j} = sp_j \cdot L_{Network_j} $$
        [S1].
    *   *Note:* Posterior scaling is **not** applied when optimizing camera parameters to allow badly initialized poses to recover [S1].

5.  **Loss Calculation:**
    *   **Image Reconstruction Loss:** Calculate Chabonnier loss $L_{Image}(g, p) = \sqrt{(g - p)^2 + 0.001^2}$ between input color $C^s$ and predicted colors $\tilde{c}$ (direct) and $\hat{c}$ (BRDF-based) [S1].
    *   **Mask Loss:** Combine Binary Cross-Entropy ($L_{BCE}$) and Background loss ($L_{Background}$ from NeRD, forcing background samples to 0):
        $$ L_{Mask} = L_{BCE} + L_{Background} $$
        [S1].
    *   **Initialization Loss:** Mean Squared Error between input color $C^s$ and base color $bc$ to prevent illumination local minima:
        $$ L_{Init} = L_{MSE}(C^s, bc) $$
        [S1].
    *   **Regularization Losses:**
        *   Normal direction loss $L_{ndir}$ [S1].
        *   Smoothness loss $L_{Smooth}$ for normal, roughness, and metallic [S1].
        *   BRDF Embedding Sparsity Loss:
            $$ L_{Dec\_Sparsity} = \frac{1}{N} \sum_i |e_i| $$
            where $e_i$ is the BRDF embedding [S1].
        *   BRDF Decoder Smoothness Loss:
            $$ L_{Dec\_Smooth} = \frac{1}{N} \sum_i |f(\theta; e_i) - f(\theta; e_i + \epsilon)| $$
            where $f(\theta)$ is the BRDF decoder, and $\epsilon$ is Gaussian noise with standard deviation 0.01 [S1].
    *   **Camera Losses:**
        *   Look-at loss $L_{lookat}$: L1 loss on the look-at vector $r_j$ to constrain the camera to look at the object [S1].
        *   Volume Padding Loss:
            $$ L_{Bounds} = \max((v - |t_j|)^2, 0) $$
            preventing cameras from going too far into the volume bound $v$ [S1].

6.  **Total Network Loss:**
    Combine all terms with optimization scheduling variables $\lambda_b$ and $\lambda_a$:
    $$ L_{Network} = \lambda_b L_{Image}(C^s, \tilde{c}) + (1 - \lambda_b) L_{Image}(C^s, \hat{c}) + L_{Mask} + \lambda_a L_{Init} + \lambda_{ndir} L_{ndir} + \lambda_{Smooth} L_{Smooth} + \lambda_{Dec\_Smooth} L_{Dec\_Smooth} + \lambda_{Dec\_Sparsity} L_{Dec\_Sparsity} $$
    [S1].

7.  **Optimization:**
    *   **Network:** Optimize using Adam optimizer with learning rate $1e-4$, exponentially decayed by an order of magnitude every 300k steps [S1].
    *   **Camera:** Optimize using Adam optimizer with learning rate $3e-3$, exponentially decayed by an order of magnitude every 70k steps [S1].
    *   **Scheduling:** Use $\lambda_c$ to increase image resolution and reduce active multiplex cameras; use $\lambda_b$ to fade direct color optimization to BRDF optimization; perform Fourier frequency annealing in early stages and delay focal length optimization [S1].

8.  **Mesh Extraction:**
    *   Extract explicit meshes with BRDF texture from the learned neural volume for use in graphics engines [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class DecompositionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(*[nn.Linear(128, 128) for _ in range(7)], nn.Linear(128, 128))
    def forward(self, x):
        return self.layers(x)

class BRDFDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress = nn.Linear(128, 16)
        self.expand = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 5))
    def forward(self, features):
        return self.expand(self.compress(features))

class SAMURAI:
    def __init__(self, num_images, fov_deg=53.13):
        self.num_images = num_images
        self.decomposition_net = DecompositionNetwork()
        self.brdf_decoder = BRDFDecoder()
        self.v = 0.5  # Sampling radius (diameter 1)
        self.epsilon_smooth = 0.01
        self.buffer_size = 1000
        self.loss_buffer = []
        self.lambda_b = 1.0
        self.lambda_a = 1.0
        self.lambda_s = 0.1
        self.optimizer_net = optim.Adam(self.decomposition_net.parameters(), lr=1e-4)
        self.optimizer_cam = optim.Adam(self.camera_params.parameters(), lr=3e-3)

    def init_cameras(self, quadrants):
        # Initialize look-at params (r, u, t, f) from quadrants and FOV
        # Not given in the sources.
        return None

    def sample_rays(self, origin, near, far, num_points=128):
        t_vals = torch.linspace(near, far, num_points)
        return origin.unsqueeze(-1) + t_vals.unsqueeze(-1)

    def compute_multiplex_weights(self, mask_losses):
        # Sj = softmax(-lambda_s * LMask_ij)
        return torch.softmax(-self.lambda_s * mask_losses, dim=0)

    def compute_posterior_scaling(self, mask_loss, image_loss):
        self.loss_buffer.append((mask_loss, image_loss))
        if len(self.loss_buffer) > self.buffer_size:
            self.loss_buffer.pop(0)
        losses = torch.tensor(self.loss_buffer)
        mu_l = torch.mean(losses)
        sigma_l = torch.std(losses)
        current_loss = mask_loss + image_loss
        sp = torch.clamp(torch.tanh((mu_l - current_loss) / sigma_l) + 1, min=1.0)
        return sp

    def forward(self, x):
        features = self.decomposition_net(x)
        sigma = features[..., 0:1]
        brdf_params = self.brdf_decoder(features)
        return sigma, brdf_params

    def render(self, ray_origins, ray_directions, camera_params):
        dist = torch.norm(ray_origins, dim=-1, keepdim=True)
        near = dist - self.v
        far = dist + self.v
        t_vals = torch.linspace(near, far, 128).unsqueeze(-1)
        xyzs = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals
        sigma, brdf_params = self.forward(xyzs)
        # Volume rendering (standard alpha compositing)
        # Compute weights based on sigma and t_vals
        # Compute direct color c_tilde and BRDF color c_hat
        # Return rendered color and mask
        # Not given in the sources.
        return None, None

    def compute_losses(self, input_color, rendered_color_tilde, rendered_color_hat, rendered_mask, input_mask, camera_params, xyzs):
        L_image_tilde = torch.sqrt((input_color - rendered_color_tilde)**2 + 0.001**2)
        L_image_hat = torch.sqrt((input_color - rendered_color_hat)**2 + 0.001**2)
        L_bce = nn.functional.binary_cross_entropy(rendered_mask, input_mask)
        L_background = torch.mean(rendered_mask * (1 - input_mask))
        L_mask = L_bce + L_background
        L_init = nn.functional.mse_loss(input_color, brdf_params[..., :3])
        # L_ndir: Normal direction loss from [54] to constrain normals to face camera
        # Not given in the sources.
        L_ndir = torch.zeros_like(input_color)
        # L_smooth: Smoothness loss for normal, roughness, metallic similar to UNISURF
        # Not given in the sources.
        L_smooth = torch.zeros_like(input_color)
        L_dec_sparsity = torch.mean(torch.abs(brdf_params))
        noise = torch.randn_like(brdf_params) * self.epsilon_smooth
        L_dec_smooth = torch.mean(torch.abs(self.brdf_decoder(self.brdf_decoder.compress(self.decomposition_net(xyzs))) - 
                                       self.brdf_decoder(self.brdf_decoder.compress(self.decomposition_net(xyzs + noise)))))
        L_lookat = torch.mean(torch.abs(camera_params.r - torch.zeros_like(camera_params.r)))
        L_bounds = torch.clamp((self.v - torch.norm(camera_params.t))**2, min=0)
        return L_image_tilde, L_image_hat, L_mask, L_init, L_ndir, L_smooth, L_dec_sparsity, L_dec_smooth, L_lookat, L_bounds

    def step(self, batch):
        multiplex_losses = []
        for cam_idx in range(4):
            cam_params = batch.camera_params + batch.jitter[cam_idx]
            rendered = self.render(batch.ray_origins, batch.ray_directions, cam_params)
            loss = self.compute_losses(batch.input_color, rendered[0], rendered[1], rendered[2], batch.input_mask, cam_params, batch.xyzs)
            multiplex_losses.append(loss)
        mask_losses = [l[2] for l in multiplex_losses]
        weights = self.compute_multiplex_weights(mask_losses)
        L_net = sum(w * l for w, l in zip(weights, multiplex_losses))
        sp = self.compute_posterior_scaling(mask_losses[0], multiplex_losses[0][0])
        L_net_scaled = sp * L_net
        L_total = (self.lambda_b * L_net_scaled[0] + (1 - self.lambda_b) * L_net_scaled[1] + 
                   L_net_scaled[2] + self.lambda_a * L_net_scaled[3] + 
                   self.lambda_ndir * L_net_scaled[4] + self.lambda_smooth * L_net_scaled[5] + 
                   self.lambda_dec_smooth * L_net_scaled[7] + self.lambda_dec_sparsity * L_net_scaled[6])
        self.optimizer_net.zero_grad()
        L_total.backward()
        self.optimizer_net.step()
        self.optimizer_cam.zero_grad()
        L_cam_total = L_total + L_net_scaled[8] + L_net_scaled[9]
        L_cam_total.mean().backward()
        self.optimizer_cam.step()
        self.update_scheduling()
```

**Parameters**
*   **Learning Rate (Network):** $1e-4$ [S1].
*   **Learning Rate (Camera):** $3e-3$ [S1].
*   **Decay (Network):** Order of magnitude every 300k steps [S1].
*   **Decay (Camera):** Order of magnitude every 70k steps [S1].
*   **Sampling Points:** 128 points per ray [S1].
*   **Network Layers:** 8 layers, 128 features [S1].
*   **BRDF Decoder Hidden Features:** 16 features [S1].
*   **Illumination Vector Size:** 128 dimensions [S1].
*   **$\epsilon$ (Smoothness Noise):** Standard deviation 0.01 [S1].
*   **Initial FOV:** 53.13 degrees [S1].
*   **$\lambda_b, \lambda_a, \lambda_c, \lambda_s$:** Optimization scheduling variables [S1].

**Edge Cases and Pitfalls**
*   **Local Minima:** Camera pose optimization is highly non-convex, and using a single camera per image leads to local minima [S1]. The multiplex strategy mitigates this by optimizing multiple poses and phasing out incorrect ones [S1].
*   **Noisy Masks:** Noisy segmentation masks from U2-Net can bias optimization [S1]. Posterior scaling handles varying noise characteristics by re-weighting images based on recent loss statistics [S1].
*   **Axis-Aligned Artifacts:** Fourier embeddings without noise offsets can cause stripes [S1]. Gaussian noise offsets are added to logarithmically spaced frequencies to prevent this [S1].
*   **Illumination Local Minima:** The object may tint incorrectly (e.g., bluish object, orange light) due to illumination ambiguity [S1]. The $L_{Init}$ loss prevents this by anchoring base color to input colors [S1].
*   **Camera Distance:** Fixed near/far bounds fail for varying distances [S1]. Dynamic bounds based on $|o| \pm v$ are required to handle arbitrary camera-object distances [S1].

## Operating characteristics
*   **Time Complexity:** Rendering 128 points per ray with an 8-layer MLP is computationally intensive [S1]. The camera multiplex (4 poses) increases per-step cost by approximately 4x, which is mitigated by dynamic re-weighting [S1].
*   **Memory Complexity:** Storing per-image illumination vectors ($128 \times q$) and maintaining a loss buffer of 1000 elements adds overhead [S1].
*   **Strengths:** Handles unconstrained in-the-wild images, varying backgrounds, and varying illuminations [S1]. Does not require correspondences (vs. SCNeRF), perfect poses (vs. BARF), or GAN training (vs. GNeRF) [S1].
*   **Limitations:** Requires manual annotation of camera pose quadrants (3-5 minutes for 80 images) [S1]. Computationally heavier due to multiplex and BRDF decomposition [S1].

## Background
SAMURAI was proposed by Mark Boss et al. in 2022 [S1]. It addresses the limitations of Neural-PIL, which required perfect camera poses and segmentation masks [S1]. It is the first method to tackle joint shape, BRDF, camera, and illumination estimation from unconstrained in-the-wild image collections with minimal user interaction [S1]. The method builds on NeRF [40] and Neural-PIL [12], incorporating ideas from NeRD [11] for background handling and BARF [34] for Fourier annealing [S1].

## Sources
[S1] SAMURAI: Shape and Material from Unconstrained Real-World Arbitrary Image Collections, https://doi.org/10.52202/068431-1914, fetched 2026-10-29
