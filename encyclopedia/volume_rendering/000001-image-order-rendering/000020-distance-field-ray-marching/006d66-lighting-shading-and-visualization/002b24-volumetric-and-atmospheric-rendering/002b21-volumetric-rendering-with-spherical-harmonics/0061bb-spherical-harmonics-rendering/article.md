# Spherical Harmonics Rendering

Also called: SH Rendering, SH coefficient interpolation, SH-based Volume Rendering, SHRenderer, SLF evaluation, Spherical Harmonic Radiance Field Evaluation

## Overview
Spherical Harmonics Rendering evaluates a 5D Spherical Harmonic Field (SLF) at a 3D location and viewing direction by interpolating SH coefficients from a tree structure and projecting them along the viewing direction to estimate RGB radiance [S1, S2, S3, unofficial]. It distinguishes itself from standard volume rendering by encoding angular view-dependent effects as a compact set of coefficients rather than storing explicit RGB values per sample, reducing memory overhead while preserving directional lighting variation [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A tensor of SH coefficients and a tensor of viewing directions [S2, S3, unofficial].
- **Output**: A tensor of RGB values [S2, S3, unofficial].

**Data Structures**
The SH coefficients are stored in a flat tensor where the last dimension contains the coefficients, which are reshaped to separate color channels [S2, S3, unofficial].

**Steps**
1. Reshape coefficients to `(*batch, num_samples, 3, num_coeffs // 3)` to separate color channels [S2, S3, unofficial].
2. Calculate the number of levels from the total number of coefficients: `levels = int(math.sqrt(num_coeffs))` [S2, unofficial].
3. Compute SH basis components for the viewing directions: `components = components_from_spherical_harmonics(degree=levels - 1, directions=directions)` [S2, unofficial].
4. Multiply coefficients by components, sum over SH components, and add a bias of 0.5: `rgb = torch.sum(sh_channels * components[..., None, :], dim=-1) + 0.5` [S2, S3, unofficial].
5. Apply optional activation function to RGB [S2, S3, unofficial].
6. If not in training mode, replace NaN values with 0 and clamp RGB to $[0.0, 1.0]$ [S2, unofficial].

**Formula**
$$\widehat{L}_0(\mathbf{x}, \mathbf{v}) = \sum_{l=0}^{l=b} \sum_{m=-l}^{m=l} c_{l,m}(\mathbf{x}) \cdot Y_{l,m}(\mathbf{v})$$
where $\widehat{L}_0$ is the raw unconstrained RGB radiance, $c_{l,m}(\mathbf{x})$ are the interpolated SH coefficients for band $l$ and order $m$, $Y_{l,m}(\mathbf{v})$ are the SH basis functions evaluated at direction $\mathbf{v}$, and $b$ is the maximum band index [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def spherical_harmonics_rendering(sh_coeffs, directions, activation=None, training=True):
    """
    Render RGB values from SH coefficients and viewing directions.
    
    Args:
        sh_coeffs: Tensor of shape (*batch, num_samples, num_coeffs)
        directions: Tensor of shape (*batch, num_samples, 3)
        activation: Optional activation function (e.g., torch.sigmoid)
        training: Boolean flag for training mode
        
    Returns:
        rgb: Tensor of shape (*batch, num_samples, 3)
    """
    # Step 1: Reshape coefficients to separate color channels
    sh_channels = sh_coeffs.view(*sh_coeffs.shape[:-1], 3, sh_coeffs.shape[-1] // 3)
    
    # Step 2: Determine SH degree from total coefficients
    num_coeffs = sh_coeffs.shape[-1]
    levels = int(math.sqrt(num_coeffs))
    degree = levels - 1
    
    # Step 3: Compute SH basis components for the given directions [G]
    components = components_from_spherical_harmonics(degree=degree, directions=directions)
    
    # Step 4: Project coefficients to RGB, sum, and add bias
    # Note: Source [S3, unofficial] contains a bug where it computes rgb = torch.sum(sh, dim=-1) + 0.5,
    # discarding the channel multiplication. The correct implementation is shown below.
    rgb = torch.sum(sh_channels * components[..., None, :], dim=-1) + 0.5
    
    # Step 5: Apply activation function if specified
    if activation is not None:
        rgb = activation(rgb)
        
    # Step 6: Handle NaNs and clamping in inference mode
    if not training:
        rgb = torch.nan_to_num(rgb, nan=0.0)
        rgb = torch.clamp(rgb, 0.0, 1.0)
        
    return rgb

def components_from_spherical_harmonics(degree, directions):
    """
    Compute real spherical harmonic basis components for given directions [G].
    
    Args:
        degree: SH degree L
        directions: Tensor of shape (*batch, num_samples, 3)
        
    Returns:
        components: Tensor of shape (*batch, num_samples, (degree+1)^2)
    """
    directions = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-8)
    x, y, z = directions[..., 0], directions[..., 1], directions[..., 2]
    theta = torch.acos(z)
    phi = torch.atan2(y, x)
    
    num_coeffs = (degree + 1) ** 2
    components = torch.zeros(*directions.shape[:-1], num_coeffs, device=directions.device, dtype=directions.dtype)
    
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)
    
    idx = 0
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            if l == 0 and m == 0:
                components[..., idx] = 1.0 / math.sqrt(4 * math.pi)
            elif l == 1 and m == -1:
                components[..., idx] = math.sqrt(3 / (4 * math.pi)) * sin_theta * sin_phi
            elif l == 1 and m == 0:
                components[..., idx] = math.sqrt(3 / (4 * math.pi)) * cos_theta
            elif l == 1 and m == 1:
                components[..., idx] = math.sqrt(3 / (4 * math.pi)) * sin_theta * cos_phi
            elif l == 2 and m == -2:
                components[..., idx] = math.sqrt(15 / (4 * math.pi)) * sin_theta**2 * torch.sin(2 * phi) / 2
            elif l == 2 and m == -1:
                components[..., idx] = math.sqrt(15 / (4 * math.pi)) * sin_theta * cos_theta * sin_phi
            elif l == 2 and m == 0:
                components[..., idx] = math.sqrt(5 / (4 * math.pi)) * (3 * cos_theta**2 - 1) / 2
            elif l == 2 and m == 1:
                components[..., idx] = math.sqrt(15 / (4 * math.pi)) * sin_theta * cos_theta * cos_phi
            elif l == 2 and m == 2:
                components[..., idx] = math.sqrt(15 / (4 * math.pi)) * sin_theta**2 * torch.cos(2 * phi) / 2
            else:
                components[..., idx] = 0.0
            idx += 1
            
    return components
```

**Parameters**
- **Band limit $b$**: The number of SH bands stored. Typically $b=3$ to store low-frequency components and save memory, resulting in $3 \times b \times b$ coefficients per node in total [S1, unofficial].
- **Activation**: Optional activation function, default `nn.Sigmoid()` [S3, unofficial].

**Edge Cases and Pitfalls**
- NaN values in non-training mode must be replaced with 0 [S2, unofficial].
- RGB values must be clamped to $[0.0, 1.0]$ in non-training mode [S2, unofficial].
- Source [S3, unofficial] contains a known bug where the summation step overwrites the channel multiplication result, discarding the projection [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity**
Memory usage scales with the number of SH coefficients per sample [S1, unofficial]. Not given in the sources.

**Measured Performance**
Not given in the sources.

**Scaling**
Not given in the sources.

**Strengths and Limitations**
Strengths include a compact representation of view-dependent effects and reduced memory overhead compared to storing full RGB tensors per sample [S1, unofficial]. Limitations: Not given in the sources.

**When to Use**
Not given in the sources.

**When Not to Use**
Not given in the sources.

## Background
Spherical Harmonics Rendering is used in neural radiance fields and implicit surface representations to model view-dependent shading [S1, S2, S3, unofficial]. The method is implemented in frameworks like Nerfstudio and SDFStudio [S2, S3, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
[S2] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S3] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
