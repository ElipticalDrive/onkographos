# HoloINR

Also called: Implicit Neural Representation for Near-Field Holotomography

## Overview
HoloINR solves the coupled inverse problem of holotomography (combining holography and tomography) using Implicit Neural Representations (INRs) specifically for near-field setups where Fresnel propagation models the physics between the object and the detector [S1, unofficial]. Unlike standard tomographic methods that assume parallel or far-field (Fraunhofer) geometry, HoloINR explicitly incorporates the magnification and diffraction effects inherent to near-field X-ray imaging, allowing for high-resolution reconstruction from holographic phase-contrast data [S1, unofficial]. It distinguishes itself from siblings like [Neural Adaptive Tomography (NeAT)](1862-neural-adaptive-tomography-neat.md) by handling the complex-valued nature of holographic measurements via Fresnel propagation rather than simple line integrals [G], and from [Canonical Neural Radiance Field for X-ray Tomography](11451-canonical-neural-radiance-field-for-x-ray-tomography.md) by supporting cone-beam near-field geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Holographic measurement data stored in an HDF5 file containing `angles` (list of floating-point numbers in $[0, \pi)$) and `data` (3D array: angles $\times$ height $\times$ width) [S1, unofficial].
*   **Output:** A trained Implicit Neural Representation (INR) model $f_\omega$ that maps 3D spatial coordinates to the complex refractive index (or attenuation coefficient) of the object [S1, unofficial].

**Data Structures:**
The geometry is defined by the `ParallelGeometry` (or `ConeBeam` for near-field) class [S1, unofficial]. The `ParallelGeometry` fields are:
*   `DSO`: float, Source-Origin distance.
*   `DSD`: float, Source-Detector distance.
*   `nDetector`: 2x1 array, pixel count.
*   `dDetector`: 2x1 array, pixel size.
*   `sDetector`: 2x1 array, total detector size.
*   `nVoxel`: 3x1 array, voxel count.
*   `dVoxel`: 3x1 array, voxel size.
*   `sVoxel`: 3x1 array, total image size.
*   `offOrigin`: 3x1 array, image center offset.
*   `offDetector`: 2x1 array, detector center offset.
*   `rotDetector`: 3x1 array, detector rotation.
*   `mode`: string, 'parallel' or 'cone'.
*   `filter`: string [S1, unofficial].

For near-field cone-beam setups, the `ConeBeam` class manages physics parameters:
*   `energy`: float, X-ray energy.
*   `_px_size`: float, pixel size.
*   `z02`: float, Source-Detector distance.
*   `z01`: float, Source-Object distance.
*   `active_px_size`: float, effective pixel size after downsampling [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Generation:** For each projection angle, generate rays originating from the X-ray source and passing through the detector pixels [S1, unofficial]. In near-field cone-beam geometry, the ray direction and origin are determined by the source position and detector pixel coordinates, accounting for magnification $M = (z_{12} + z_{01}) / z_{01}$ where $z_{12} = z_{02} - z_{01}$ [S1, unofficial].
2.  **Ray Point Sampling:** Compute normalized t-values along the ray [S1, unofficial]. Interpolate between near and far bounds to get z-values [S1, unofficial]. Compute 3D points as $\mathbf{pts} = \mathbf{rays\_o} + \mathbf{rays\_d} \times z\_vals$ [S1, unofficial]. Clamp points to $[-\text{bound}, \text{bound}]$ [S1, unofficial].
3.  **Chunked Network Evaluation:** Split rays into batches of size `netchunk` (default 1024) to control VRAM usage [S1, unofficial]. For each chunk, pass points to the INR model [S1, unofficial]. The INR consists of an encoder, linear layers with skip connections, and LeakyReLU activations [S1, unofficial]. The output is summed over the z-dimension (`dim=-2`) and concatenated along the ray dimension [S1, unofficial].
4.  **Segment Distance Weighting:** Compute segment distances: $\text{dists} = (z\_vals[..., 1:] - z\_vals[..., :-1]) \times ||\mathbf{rays\_d}||$ [S1, unofficial]. Append $10^{-10}$ to the last segment to prevent zero-length division [S1, unofficial]. Compute accumulation: $\text{acc} = \sum (\text{raw} \times \text{dists}, \text{dim}=-2)$ [S1, unofficial].
5.  **Fresnel Propagation:** Apply Fresnel propagation to the accumulated complex field to simulate the holographic measurement at the detector [S1, unofficial]. The Fresnel number is calculated as $Fr = dx_{eff}^2 / (\lambda z_{eff})$, where $dx_{eff} = dx / M$ and $z_{eff} = z_{12} / M$ [S1, unofficial].
6.  **Loss Computation:** Compute the loss between the propagated hologram and the measured holographic data [S1, unofficial]. Apply Isotropic Total Variation regularization: $\text{TV} = \text{mean}(\sqrt{dx^2 + dy^2 + dz^2 + 10^{-6}})$, where $dx, dy, dz$ are finite differences along the axes [S1, unofficial].
7.  **Optimization:** Update network parameters $\omega$ using gradient descent (e.g., Adam) [S1, unofficial]. Limit gradient computation to `num_grad_samples` (default 1000) rays per pass [S1, unofficial]. Apply `downsampling` factor (typical 4 or 8) to `n_samples` to reduce computation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class HoloINRModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, skips, bound, encoder, input_cat_dims, out_dim, last_activation):
        super().__init__()
        self.bound = bound
        self.encoder = encoder
        self.input_cat_dims = input_cat_dims
        self.in_dim = encoder.output_dim + input_cat_dims

        self.layers = nn.ModuleList([nn.Linear(self.in_dim, hidden_dim)] + [
            nn.Linear(hidden_dim, hidden_dim) if i not in skips else nn.Linear(hidden_dim + self.in_dim, hidden_dim)
            for i in range(1, num_layers - 1, 1)
        ])
        self.layers.append(nn.Linear(hidden_dim, out_dim))

        self.activations = nn.ModuleList([nn.LeakyReLU() for _ in range(num_layers - 1)])
        self.last_activation = last_activation

    def forward(self, x, cat_args=None):
        x = x / self.bound
        x = self.encoder(x, 1)
        if cat_args is not None:
            x = torch.cat((x, cat_args), dim=-1)

        input_pts = x[..., :self.in_dim]

        for i, layer in enumerate(self.layers):
            if i in [s + 1 for s in self.skips]:
                x = torch.cat([x, input_pts], dim=-1)
            x = layer(x)
            if i < len(self.activations):
                x = self.activations[i](x)
            else:
                x = self.last_activation(x)
        return x

def generate_rays(source_z01, detector_z02, detector_width, detector_height, pixel_size):
    """Generates rays for cone-beam geometry from a point source at z=0."""
    y = torch.arange(detector_height) * pixel_size - detector_height * pixel_size / 2
    x = torch.arange(detector_width) * pixel_size - detector_width * pixel_size / 2
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    det_pts = torch.stack([xx, yy, torch.full_like(xx, detector_z02)], dim=-1)
    rays_d = det_pts / torch.norm(det_pts, dim=-1, keepdim=True)
    rays_o = torch.zeros_like(rays_d)
    return rays_o, rays_d

def fresnel_propagate(field, wavelength, propagation_distance, pixel_size, device):
    """Standard Fresnel propagation via FFT."""
    has_batch = field.dim() == 3
    if not has_batch:
        field = field.unsqueeze(0)

    H, W = field.shape[-2:]
    fx = torch.fft.fftfreq(W, d=pixel_size, device=device)
    fy = torch.fft.fftfreq(H, d=pixel_size, device=device)
    fx, fy = torch.meshgrid(fx, fy, indexing='ij')
    H_fresnel = torch.exp(1j * 2 * torch.pi * propagation_distance * torch.sqrt(1/wavelength**2 - fx**2 - fy**2))
    H_fresnel[torch.isnan(H_fresnel)] = 0.0

    U_in = torch.fft.fft2(field, dim=(-2, -1))
    U_out = torch.fft.ifft2(U_in * H_fresnel, dim=(-2, -1))
    if not has_batch:
        return U_out.squeeze(0)
    return U_out

def render_hologram(rays_o, rays_d, z_vals, model, netchunk=1024, bound=1.0):
    """Renders holographic measurements from INR."""
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
    pts = torch.clamp(pts, -bound, bound)

    raw_outputs = []
    num_rays = pts.shape[0]
    for i in range(0, num_rays, netchunk):
        chunk_pts = pts[i:i+netchunk]
        raw = model(chunk_pts)
        raw_outputs.append(raw)

    raw = torch.cat(raw_outputs, dim=0)

    dists = (z_vals[..., 1:] - z_vals[..., :-1]) * torch.norm(rays_d, dim=-1, keepdim=True)
    last_dist = torch.ones_like(dists[..., 0:1]) * 1e-10
    dists = torch.cat([dists, last_dist], dim=-1)

    acc = torch.sum(raw * dists, dim=-2)

    if torch.isnan(acc).any() or torch.isinf(acc).any():
        print("Warning: NaN or Inf detected in accumulated output")

    return acc

def compute_tv_loss(volume):
    """Computes Isotropic Total Variation regularization."""
    dx = torch.diff(volume, dim=1)
    dy = torch.diff(volume, dim=2)
    dz = torch.diff(volume, dim=3)
    tv = torch.mean(torch.sqrt(dx**2 + dy**2 + dz**2 + 1e-6))
    return tv

def optimize_holoinr(data, angles, model, optimizer, netchunk=1024, num_grad_samples=1000, downsampling=4):
    """Optimization loop for HoloINR."""
    n_samples = 256
    effective_n_samples = n_samples // downsampling

    for angle, hologram in zip(angles, data):
        rays_o, rays_d = generate_rays(source_z01=0.1, detector_z02=1.0, detector_width=512, detector_height=512, pixel_size=0.0001)
        
        near, far = 0.0, 1.0
        t_vals = torch.linspace(near, far, effective_n_samples)
        z_vals = t_vals * torch.norm(rays_d, dim=-1, keepdim=True)

        if rays_o.shape[0] > num_grad_samples:
            indices = torch.randperm(rays_o.shape[0])[:num_grad_samples]
            rays_o, rays_d, z_vals = rays_o[indices], rays_d[indices], z_vals[indices]

        rendered_hologram = render_hologram(rays_o, rays_d, z_vals, model, netchunk)
        propagated_hologram = fresnel_propagate(rendered_hologram, wavelength=0.01, propagation_distance=0.9, pixel_size=0.0001, device=rays_o.device)

        loss = torch.mean((propagated_hologram - hologram)**2)
        # tv_loss = compute_tv_loss(volume)
        # loss = loss + tv_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Parameters:**
*   `netchunk`: Controls VRAM usage by limiting the number of rays processed per network forward pass. Default: 1024 [S1, unofficial].
*   `num_grad_samples`: Maximum number of rays to compute gradients for during the render pass. Default: 1000 [S1, unofficial].
*   `downsampling`: Factor applied to `n_samples` during optimization to reduce computation. Typical values: 4 or 8 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero-distance numerical instability:** The last segment distance is explicitly set to $10^{-10}$ to prevent division by zero or NaN propagation when computing `acc = sum(raw * dists)` [S1, unofficial].
*   **Memory overflow during rendering:** If VRAM is exhausted, decrease `netchunk` or `num_grad_samples` to reduce per-pass ray counts and gradient samples [S1, unofficial].
*   **NaN/Inf propagation:** The render function explicitly checks for NaN or Inf values in the accumulated output and prints a warning if detected [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of rays, samples per ray, and network depth [G]. Chunking (`netchunk`) limits parallelism but controls memory [S1, unofficial]. Downsampling (`downsampling`) reduces the number of samples per ray, significantly speeding up convergence at the cost of resolution [S1, unofficial].
*   **Memory Complexity:** Proportional to `netchunk` and the number of network parameters [G]. High-resolution reconstructions require large `netchunk` or careful chunking [G].
*   **Measured Performance:** Tested on Nvidia H100 or H200 GPUs [S1, unofficial]. Performance is expected to be significantly slower on older GPUs [S1, unofficial].
*   **Strengths:** Handles near-field holographic data directly, incorporating Fresnel propagation physics [S1, unofficial]. Implicit representation allows for continuous, high-resolution reconstruction without voxel discretization artifacts [G].
*   **Limitations:** Computationally expensive due to the need for many network evaluations per ray [G]. Sensitive to VRAM limits [S1, unofficial]. Requires careful tuning of `netchunk` and `downsampling` [S1, unofficial].
*   **When to use:** Near-field X-ray holotomography where phase contrast is significant and traditional parallel-beam assumptions fail [S1, unofficial].
*   **When not to use:** Far-field tomography where simpler, faster methods like [Canonical Neural Radiance Field for X-ray Tomography](11451-canonical-neural-radiance-field-for-x-ray-tomography.md) are sufficient [G].

## Background
HoloINR was introduced by Johannes Gruen, Sebastian Eberle, Imke Greving, Silja Flenner, Martin Burger, Christian G. Schroer, and Johannes Hagemann in 2026 at the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) [S1, unofficial]. The work addresses the limitations of traditional tomographic reconstruction in near-field X-ray imaging, where diffraction effects (Fresnel propagation) play a crucial role [S1, unofficial]. By using Implicit Neural Representations, the method achieves high-resolution, artifact-free reconstructions from holographic data [S1, unofficial]. The code is available in the DESY-FS-PETRA/HoloINR repository [S1, unofficial].

## Sources
[S1] DESY-FS-PETRA/HoloINR, https://github.com/DESY-FS-PETRA/HoloINR, fetched 2026-10-27 (unofficial)
