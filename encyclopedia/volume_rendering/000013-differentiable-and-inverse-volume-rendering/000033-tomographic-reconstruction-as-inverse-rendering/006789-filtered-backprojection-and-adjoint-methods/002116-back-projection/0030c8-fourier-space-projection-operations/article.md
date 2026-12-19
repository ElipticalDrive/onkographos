# Fourier-space Projection Operations

Also called: torch-projectors, Fourier-slice projection, RFFT-based projection

## Overview
Fourier-space projection operations compute 2D and 3D forward and backward projection operators by applying geometric transformations and interpolation entirely in the frequency domain [S1, unofficial]. It distinguishes itself from spatial-domain methods like [Radon Transform (Direct)](17030-radon-transform-direct.md) by operating exclusively in PyTorch's Real Fast Fourier Transform (RFFT) format without intermediate format changes, offering significant performance gains for differentiable tomographic reconstruction pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Reconstruction volume tensor (RFFT format), rotation matrices, and translation shift vectors [S1, unofficial].
*   **Output:** Projection tensor (sinogram) for forward projection; reconstructed volume for back-projection [S1, unofficial].

**Data Structures and Layouts:**
All tensors use PyTorch's RFFT format following FFTW conventions [S1, unofficial]. Spatial dimensions must be even-sized [S1, unofficial].
*   **2D Reconstruction:** Shape `[B, N, N/2+1]`, where $B$ is batch size, $N$ is spatial size (even) [S1, unofficial].
*   **3D Reconstruction:** Shape `[B, D, H, W/2 + 1]`, where $B$ is batch, $D, H, W$ are spatial dimensions (even) [S1, unofficial].
*   **Projection:** Shape `[B, P, N, N/2+ 1]`, where $P$ is the pose dimension [S1, unofficial].
*   **2D Rotation Matrix:** Shape `[B, P, 2, 2]` [S1, unofficial].
*   **3D Rotation Matrix:** Shape `[B, P, 3, 3]` [S1, unofficial].
*   **Translation Shift Vector:** Shape `[B, P, 2]` [S1, unofficial].
Batch broadcasting is supported: $B$ can be 1 or match the reconstruction batch size, and the $P$ dimension in either rotations or shifts (but not both) can be 1 for shared values across poses [S1, unofficial].

**Parameters:**
*   **Interpolation Kernel:** Linear (bilinear for 2D, trilinear for 3D) or Cubic (Catmull-Rom) [S1, unofficial].
*   **Catmull-Rom Parameter:** $a = -0.5$ [S1, unofficial].

**Steps:**
1.  **Preprocessing Convention:** Data must be shifted (`fftshift`) in real space to center the zero-frequency component at the 0th tensor element before the initial FFT, and inverse-shifted (`ifftshift`) after the final IFFT to restore conventional centering [S1, unofficial].
2.  **Phase Modulation (Translation):** Apply translation shifts via phase modulation in Fourier space [S1, unofficial]. Positive shift values move image contents along the positive axis direction [S1, unofficial]. For back-projection, shifts are applied in the opposite direction to ensure the adjoint relationship [S1, unofficial].
3.  **Rotation:** Apply rotation matrices to the frequency coordinates [S1, unofficial].
4.  **Interpolation:** Sample the Fourier data at non-integer coordinates using the selected kernel [S1, unofficial]. Linear uses bilinear (2D) or trilinear (3D) interpolation [S1, unofficial]. Cubic uses separable Catmull-Rom kernels [S1, unofficial]. Bicubic samples a $4 \times 4$ neighborhood; tricubic samples a $4 \times 4 \times 4$ neighborhood [S1, unofficial]. The final value is the separable product of 1D kernel evaluations along each dimension [S1, unofficial].
5.  **Catmull-Rom Kernel Function:**
    $$w(s) = \begin{cases} (a+2)|s|^3 - (a+3)|s|^2 + 1 & \text{if } |s| \leq 1 \\ a|s|^3 - 5a|s|^2 + 8a|s| - 4a & \text{if } 1 < |s| \leq 2 \\ 0 & \text{if } |s| > 2 \end{cases}$$
    where $a = -0.5$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def catmull_rom(s, a=-0.5):
    abs_s = torch.abs(s)
    w = torch.zeros_like(abs_s)
    mask1 = abs_s <= 1.0
    mask2 = (abs_s > 1.0) & (abs_s <= 2.0)
    w[mask1] = (a + 2) * abs_s[mask1]**3 - (a + 3) * abs_s[mask1]**2 + 1
    w[mask2] = a * abs_s[mask2]**3 - 5 * a * abs_s[mask2]**2 + 8 * a * abs_s[mask2] - 4 * a
    return w

def interpolate_fourier(volume, coords, mode, kernel_fn):
    """
    volume: [B, D, H, W_half]
    coords: [B, P, D, H, W_half, dim]
    Returns interpolated tensor of shape [B, P, D, H, W_half]
    Implements separable interpolation along each dimension [S1, unofficial]
    """
    B, P, D, H, W_half, dim = coords.shape
    vol_flat = volume.view(B * P, D, H, W_half)
    coords_flat = coords.view(B * P, D, H, W_half, dim)
    current = vol_flat
    
    for d_idx in range(dim):
        c = coords_flat[..., d_idx]
        c_floor = torch.floor(c).long()
        c_ceil = c_floor + 1
        max_idx = current.shape[d_idx + 1] - 1
        c_floor = torch.clamp(c_floor, 0, max_idx)
        c_ceil = torch.clamp(c_ceil, 0, max_idx)
        
        idx_f = c_floor.unsqueeze(d_idx + 1).expand_as(current)
        idx_c = c_ceil.unsqueeze(d_idx + 1).expand_as(current)
        val_f = torch.gather(current, d_idx + 1, idx_f)
        val_c = torch.gather(current, d_idx + 1, idx_c)
        
        t = c - c_floor.float()
        if mode == 'linear':
            w_f = 1.0 - t
            w_c = t
        else:
            w_f = kernel_fn(-t)
            w_c = kernel_fn(1.0 - t)
        current = val_f * w_f + val_c * w_c
        
    return current.view(B, P, D, H, W_half)

def fourier_projection(volume, rotation_matrices, translation_shifts, mode='linear'):
    """
    volume: [B, D, H, W/2+1] (3D RFFT) or [B, N, N/2+1] (2D RFFT)
    rotation_matrices: [B, P, 3, 3] or [B, P, 2, 2]
    translation_shifts: [B, P, 2]
    mode: 'linear' or 'cubic'
    """
    B, P = rotation_matrices.shape[:2]
    is_3d = volume.dim() == 4
    dim = 3 if is_3d else 2

    # 1. Generate frequency grid and center at origin
    if is_3d:
        D, H, W_half = volume.shape[1], volume.shape[2], volume.shape[3]
        grid = torch.meshgrid(torch.arange(D), torch.arange(H), torch.arange(W_half), indexing='ij')
        grid = [g.float() - g.shape[0] // 2 for g in grid]
    else:
        N = volume.shape[1]
        grid = torch.meshgrid(torch.arange(N), torch.arange(N // 2 + 1), indexing='ij')
        grid = [g.float() - g.shape[0] // 2 for g in grid]

    grid_tensor = torch.stack(grid, dim=-1)  # [D, H, W_half, dim] or [N, N/2+1, 2]

    # 2. Rotate frequency coordinates
    rotated_grid = torch.einsum('bpm, hwm -> bhwpm', rotation_matrices, grid_tensor)

    # 3. Phase modulation for translation
    shift_expanded = translation_shifts.unsqueeze(-2).unsqueeze(-2).unsqueeze(-2)  # [B, P, 1, 1, 1, 2]
    phase = -2.0 * torch.pi * torch.sum(rotated_grid[..., :2] * shift_expanded, dim=-1)
    phase_mod = torch.exp(1j * phase)  # [B, P, D, H, W_half]

    # 4. Interpolation in Fourier space
    interpolated = interpolate_fourier(volume, rotated_grid, mode, catmull_rom)

    # 5. Apply phase modulation and return
    projected_volume = interpolated * phase_mod
    return projected_volume
```

## Subtopics

### [TorchRadon](7278-torchradon.md)
TorchRadon is a PyTorch-integrated library providing differentiable forward and backward Radon projection operators. It solves the problem of computing line integrals and their gradients within deep learning pipelines, enabling end-to-end training for tomographic reconstruction models. It distinguishes itself from non-differentiable alternatives by allowing backpropagation of gradients through the projection and back-projection steps, which is essential for gradient-based optimization in generative tomography.

### [Radon Transform (Direct)](17030-radon-transform-direct.md)
Computes the Radon transform (sinogram) of a batch of multi-channel images by rotating the image and summing along one axis for each angle. It differs from [TorchRadon](7278-torchradon.md) by operating directly in the spatial domain via explicit rotation and summation, rather than relying on Fourier-space approximations.

### Forward Projection (Differentiable GPU Ray Projector)
A differentiable simulation of the X-ray projection process, implemented by rotating the volume and summing along one axis [S2, unofficial]. For each angle in the angles list, it rotates the volume around the Z-axis, sums the rotated volume along the first dimension (depth) to create a 2D projection, and stacks all 2D projections into a single tensor [S2, unofficial]. Rotation is performed using `affine_grid` and `grid_sample` with `align_corners=False` [S2, unofficial].

## Operating characteristics
*   **Performance:** Optimized for CPU, Apple Silicon (MPS), and CUDA devices [S1, unofficial]. Outperforms `torch-fourier-slice` by 1–2 orders of magnitude [S1, unofficial].
*   **Complexity:** Depends on the FFT size and interpolation neighborhood [S1, unofficial].
*   **Strengths:** Differentiable, high performance, supports linear and cubic interpolation, handles batch and pose dimensions via broadcasting [S1, unofficial].
*   **Limitations:** Requires even-sized square/cubic spatial dimensions [S1, unofficial]. RFFT format imposes constraints on the last dimension size ($N/2+1$) [S1, unofficial].

## Background
Originated from the need for high-performance differentiable projection operators in electron tomography and machine learning-based reconstruction [S1, unofficial]. The `torch-projectors` library was introduced to address the slowness of PyTorch's built-in operations for these tasks [S1, unofficial]. It follows FFTW conventions for RFFT format [S1, unofficial].

## Sources
[S1] torch-projectors: A High-Performance Differentiable Projection Library for PyTorch, https://doi.org/10.64898/2026.03.10.710885, fetched 2026-10-26 (unofficial)
[S2] ayush-chauhan-1202/physics-aware-ct-reconstruction, https://github.com/ayush-chauhan-1202/physics-aware-ct-reconstruction, fetched 2026-10-27 (unofficial)
