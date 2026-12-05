# DeblurNeRF

Also called: Deblur-NeRF, Deblur-NeRF: Neural Radiance Fields from Blurry Images

## Overview
DeblurNeRF reconstructs a sharp Neural Radiance Field (NeRF) from blurry input images by explicitly modeling the blurring process via an analysis-by-synthesis approach [S1, S3]. It differs from sibling methods like [DP-NeRF](13737-ie-nerf.md) by using a Deformable Sparse Kernel (DSK) to approximate spatially varying blur as pixel-wise independent ray transformations, rather than scene-wise shared rigid transformations [S3]. The method jointly optimizes the NeRF parameters and the blur kernel parameters during training, allowing the NeRF to recover sharp geometry and appearance, which are then rendered directly at inference time without the blur module [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ blurry input images $\{B_m\}_{m=1}^M$ with known camera poses (origin $\mathbf{o}_m$, direction $\mathbf{d}_m$) [S1].
*   **Outputs:** A sharp NeRF function $F_\Theta$ and a Deformable Sparse Kernel module $G_\Phi$ [S1]. At inference, the output is a sharp novel view image [S1].

**Data Structures:**
1.  **NeRF ($F_\Theta$):** An MLP mapping 5D input $(\mathbf{x}, \mathbf{d})$ to color $\mathbf{c}$ and density $\sigma$ [S1].
    *   Input: 3D position $\mathbf{x}$, 2D viewing direction $\mathbf{d}$.
    *   Output: Color $\mathbf{c} \in \mathbb{R}^3$, Density $\sigma \in \mathbb{R}$.
    *   Internal: Uses positional encoding $\gamma_L$ for inputs [S1].
2.  **Deformable Sparse Kernel ($G_\Phi$):** An MLP mapping pixel location and view embedding to kernel parameters [S1].
    *   Input: Pixel coordinate $\mathbf{p} \in \mathbb{R}^2$, Canonical kernel location $\mathbf{q}^0 \in \mathbb{R}^2$, View embedding $\mathbf{l} \in \mathbb{R}^{32}$ [S1].
    *   Output: For each of $N$ kernel points, a tuple $(\Delta \mathbf{o}_q, \Delta \mathbf{q}, w_q)$ [S1].
        *   $\Delta \mathbf{o}_q \in \mathbb{R}^3$: Ray origin translation.
        *   $\Delta \mathbf{q} \in \mathbb{R}^2$: Location deformation (applied to pixel coordinate to derive new direction).
        *   $w_q \in \mathbb{R}$: Composition weight.
    *   Structure: 4 fully-connected hidden layers, 64 channels each, ReLU activations. Shortcut connection from first to last layer [S1].
3.  **Canonical Kernel:** A set of $N$ fixed 2D locations $N^0(\mathbf{p}) = \{\mathbf{q}^0_i\}_{i=0}^{N-1}$ distributed around pixel $\mathbf{p}$ [S1].

**Parameters:**
*   $N$: Number of sparse kernel points per pixel. Default: 5 [S1].
*   $L$: Highest frequency in positional encoding. Controls smoothness [S1].
*   $\epsilon$: Initialization gain for DSK outputs. Default: 0.1 [S1].
*   $\lambda_a$: Weight for reconstruction loss. Default: 0.1 [S1].
*   $\lambda_o$: Weight for alignment loss. Default: 10 [S1].
*   View embedding length: 32 [S1].
*   Batch size: 1024 rays [S1].
*   Samples per ray: 64 coarse, 64 fine [S1].
*   Optimizer: Adam with default parameters [S1].
*   Learning rate: Starts at $5 \times 10^{-4}$, decays exponentially to $8 \times 10^{-5}$ [S1].
*   Training duration: 200k iterations on a single NVIDIA V100 GPU [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DeblurNeRF:
    def __init__(self, num_kernel_points=5, view_embedding_dim=32, 
                 dsk_hidden_channels=64, dsk_hidden_layers=4, 
                 nerf_freq_L=10, init_gain=0.1):
        self.N = num_kernel_points
        self.epsilon = init_gain
        self.nerf = NeRFMLP(freq_L=nerf_freq_L)
        self.dsk = DSKMLP(hidden_channels=dsk_hidden_channels, 
                          hidden_layers=dsk_hidden_layers)
        self.view_embeddings = nn.Parameter(torch.randn(1, view_embedding_dim))
        # Canonical offsets relative to pixel center (e.g., cross pattern)
        self.canonical_offsets = torch.tensor([
            [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]
        ], dtype=torch.float32)

    def positional_encoding(self, x, freq_L=10):
        scales = torch.tensor([2**i for i in range(freq_L)], dtype=x.dtype)
        scaled_x = x.unsqueeze(-1) * (scales * torch.pi).unsqueeze(0)
        return torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)

    def render_ray(self, ray_o, ray_d, num_samples=128):
        t_vals = torch.linspace(0.0, 1.0, num_samples)
        points = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_vals.unsqueeze(0)
        points_enc = self.positional_encoding(points)
        dirs_enc = self.positional_encoding(ray_d.repeat(num_samples, 1))
        inputs = torch.cat([points_enc, dirs_enc], dim=-1)
        color, sigma = self.nerf(inputs)
        deltas = t_vals[1:] - t_vals[:-1]
        alpha = 1.0 - torch.exp(-sigma * deltas)
        transmittance = torch.cumprod(torch.exp(-sigma * deltas), dim=0)
        transmittance = torch.cat([torch.ones_like(transmittance[:, :1]), transmittance], dim=1)
        weights = alpha * transmittance
        return torch.sum(weights.unsqueeze(-1) * color, dim=0)

    def dsk_forward(self, pixel_p, view_emb):
        rays = []
        for i in range(self.N):
            q0 = self.canonical_offsets[i]
            input_vec = torch.cat([pixel_p, q0, view_emb])
            out = self.dsk(input_vec)
            delta_o, delta_q, w = out[:, :3], out[:, 3:5], out[:, 5:6]
            delta_o, delta_q, w = delta_o * self.epsilon, delta_q * self.epsilon, w * self.epsilon
            q = q0 + delta_q
            d_q = torch.nn.functional.normalize(torch.cat([q, torch.ones_like(q[:, :1])], dim=-1), dim=-1)
            o_q = self.current_ray_origin + delta_o
            rays.append((o_q, d_q, w))
        return rays

    def train_step(self, batch):
        self.nerf.train()
        self.dsk.train()
        total_loss = 0.0
        align_loss_total = 0.0
        for blurry_img, pose, view_idx in zip(batch['blurry_images'], batch['camera_poses'], batch['view_indices']):
            H, W = blurry_img.shape[:2]
            pixel_coords = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
            pixel_coords = torch.stack([pixel_coords[0].float(), pixel_coords[1].float()], dim=-1)
            blurry_pred = torch.zeros_like(blurry_img)
            view_emb = self.view_embeddings[view_idx]
            for y in range(H):
                for x in range(W):
                    p = pixel_coords[y, x]
                    o, d = self.get_ray_from_pose(pose, p)
                    self.current_ray_origin = o
                    dsk_rays = self.dsk_forward(p, view_emb)
                    blurred_colors, weights = [], []
                    for j, (o_q, d_q, w) in enumerate(dsk_rays):
                        c_q = self.render_ray(o_q, d_q)
                        blurred_colors.append(c_q)
                        weights.append(w)
                        if j == 0:
                            align_loss_total += torch.sum((self.canonical_offsets[0] - p)**2)
                            align_loss_total += 10 * torch.sum((o_q - o)**2)
                    blurred_colors = torch.stack(blurred_colors)
                    weights = torch.stack(weights)
                    weights = weights / weights.sum()
                    sharp_sum = torch.sum(blurred_colors * weights, dim=0)
                    blurry_pred[y, x] = torch.pow(sharp_sum.clamp(min=0), 1/2.2)
            recon_loss = torch.sum((blurry_pred - blurry_img)**2)
            total_loss += recon_loss + 0.1 * align_loss_total
        total_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return total_loss.item()

    def render_sharp_view(self, pose, H, W):
        self.nerf.eval()
        image = torch.zeros(H, W, 3)
        for y in range(H):
            for x in range(W):
                p = torch.tensor([x, y], dtype=torch.float32)
                o, d = self.get_ray_from_pose(pose, p)
                c = self.render_ray(o, d)
                image[y, x] = torch.pow(c.clamp(min=0), 1/2.2)
        return image

class NeRFMLP(nn.Module):
    def __init__(self, freq_L=10):
        super().__init__()
        self.freq_L = freq_L
    def forward(self, x):
        return torch.randn(x.shape[0], 3), torch.randn(x.shape[0], 1)

class DSKMLP(nn.Module):
    def __init__(self, hidden_channels=64, hidden_layers=4):
        super().__init__()
        in_dim = 2 + 2 + 32
        layers = []
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_channels))
            layers.append(nn.ReLU())
            in_dim = hidden_channels
        layers.append(nn.Linear(hidden_channels, 3 + 2 + 1))
        self.net = nn.Sequential(*layers)
        self.shortcut = nn.Linear(hidden_channels, 3 + 2 + 1)
    def forward(self, x):
        h = self.net[0](x)
        h = self.net[1](h)
        shortcut_out = h
        for i in range(2, len(self.net)-1):
            h = self.net[i](h)
        return self.net[-1](h) + self.shortcut(shortcut_out)

    def get_ray_from_pose(self, pose, p):
        # Standard pinhole camera projection [G]
        pass
```

**Steps:**
1.  **Initialize:** Set up NeRF $F_\Theta$ and DSK MLP $G_\Phi$. Initialize DSK outputs with small gain $\epsilon=0.1$ to keep optimized rays close to input rays [S1]. Initialize view embeddings for each input view [S1].
2.  **Ray Generation:** For each pixel $\mathbf{p}$ in a blurry input image, generate a canonical set of $N$ locations $N^0(\mathbf{p})$ [S1].
3.  **DSK Prediction:** For each canonical location $\mathbf{q}^0 \in N^0(\mathbf{p})$, feed $(\mathbf{p}, \mathbf{q}^0, \mathbf{l})$ into $G_\Phi$ to predict $(\Delta \mathbf{o}_q, \Delta \mathbf{q}, w_q)$ [S1].
4.  **Ray Deformation:** Compute deformed ray origin $\mathbf{o}_q = \mathbf{o} + \Delta \mathbf{o}_q$ and deformed direction $\mathbf{d}_q$ derived from deformed pixel location $\mathbf{q} = \mathbf{q}^0 + \Delta \mathbf{q}$ [S1].
5.  **Rendering:** Render each deformed ray $\mathbf{r}_q$ using $F_\Theta$ to obtain color $\mathbf{c}_q$ [S1].
6.  **Blending:** Compute the predicted blurry color $\hat{\mathbf{b}}_\mathbf{p}$ by weighting and summing the rendered colors, followed by gamma correction: $\hat{\mathbf{b}}_\mathbf{p} = (\sum_{q} w_q \mathbf{c}_q)^{1/2.2}$ [S1].
7.  **Loss Computation:**
    *   Reconstruction Loss: $L_{reconstruct} = \|\hat{\mathbf{b}}_\mathbf{p} - \mathbf{b}^{gt}_\mathbf{p}\|_2^2$ [S1].
    *   Alignment Loss: $L_{align} = \|\mathbf{q}^0 - \mathbf{p}\|_2^2 + \lambda_o \|\Delta \mathbf{o}_{q^0}\|_2^2$ for the center ray, to prevent non-rigid distortion [S1].
    *   Total Loss: $L = L_{reconstruct} + \lambda_a L_{align}$ [S1].
8.  **Optimization:** Update $F_\Theta$ and $G_\Phi$ using Adam optimizer [S1].
9.  **Inference:** Render rays directly from $F_\Theta$ without DSK deformation to produce sharp novel views [S1].

**Edge Cases and Pitfalls:**
*   **Non-rigid Distortion:** If all components are freely optimized, the NeRF may undergo non-rigid distortion to match the blur. This is mitigated by the alignment loss $L_{align}$ [S1].
*   **Positional Encoding:** Using positional encoding on the pixel input $\mathbf{p}$ of $G_\Phi$ was tested but found not to help, likely because the spatially-varying kernel changes gradually [S1].
*   **3D Inconsistency:** Pixel-wise independent optimization of the blur kernel can incur inconsistency in 3D geometry and appearance compared to methods using scene-wise shared transformations [S3].

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive as it requires rendering $N$ rays per pixel during each training step [S1]. Inference runs at standard NeRF speed [S1].
*   **Memory Complexity:** Requires storing the NeRF MLP, DSK MLP, and view embeddings [S1]. The DSK MLP is small (4 layers, 64 channels) [S1].
*   **Performance:** On synthetic scenes, DeblurNeRF achieves higher PSNR/SSIM and lower LPIPS compared to ablations without gamma correction, alignment, or origin optimization [S1]. It is suited for moderate blur [S2].
*   **Strengths:** Handles both camera motion blur and defocus blur. Recovers sharp novel views. Efficient approximation compared to physically grounded models like BAD-NeRF [S2].
*   **Limitations:** Pixel-wise independent blur modeling may lead to 3D inconsistency [S3]. Less effective for severe motion blur compared to trajectory-based methods [S2].

## Background
DeblurNeRF was introduced by Xiaoyu Li et al. in 2021/2022 [S1]. It is the first method to recover a sharp NeRF from blurry input images using an analysis-by-synthesis approach [S1]. It builds on the standard NeRF architecture [G] and addresses the degradation of reconstruction quality caused by defocus or motion blur in real-world captures [S1]. The method was tested on synthetic scenes generated with Blender and real-world scenes captured with a Canon EOS RP [S1].

## Sources
[S1] Deblur-NeRF: Neural Radiance Fields from Blurry Images, https://doi.org/10.1109/cvpr52688.2022.01252, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Sparse-DeRF: Deblurred Neural Radiance Fields From Sparse View, https://doi.org/10.1109/tpami.2025.3563398, fetched 2026-10-27
