# APMGSRN Grid Initialization and Transformation

Also called: APMGSRN Grid Initialization, APMGSRN Transformation

## Overview
APMGSRN Grid Initialization and Transformation is a method for initializing and transforming multiple learnable feature grids using affine transformation matrices to map global coordinates to local grid spaces [S1, unofficial]. It solves the problem of efficiently sampling high-dimensional feature data by distributing feature storage across multiple sparse grids and learning their spatial alignment [S1, unofficial]. It differs from the parent [Affine Grid Generator](17142-affine-grid-generator.md) by managing a collection of independent grids with specific initialization strategies (default, small, large) and integrating feature density computation and bilinear sampling directly into the transformation pipeline [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** `x` (global coordinates tensor of shape `[batch, n_dims]`), `n_grids` (number of feature grids), `n_features` (number of feature channels per grid), `feat_grid_shape` (spatial dimensions of each grid, e.g., `[16, 16, 16]`), `n_dims` (dimensionality of the space, e.g., 3), `grid_initialization` (string flag for initialization mode: `'default'`, `'small'`, or `'large'`), `volume_min` and `volume_max` (target volume range for output scaling), and `requires_padded_feats` (boolean flag for padding feature dimensions) [S1, unofficial].
*   **Outputs:** `y` (transformed and decoded feature values, scaled to `[volume_min, volume_max]`) [S1, unofficial].

**Data Structures**
1.  **Feature Grids:** Tensor of shape `[n_grids, n_features] + feat_grid_shape` with dtype `float32` [S1, unofficial].
2.  **Transformation Matrices:** Tensor of shape `[n_grids, n_dims+1, n_dims+1]` with dtype `float32` [S1, unofficial].
3.  **Feature Density Coefficients:** Scalar values computed per grid based on the determinant of the transformation sub-matrix [S1, unofficial].

**Initialization**
The feature grids are initialized uniformly in the range `[-0.0001, 0.0001]` [S1, unofficial].

The transformation matrices are initialized based on the `grid_initialization` flag [S1, unofficial]:

*   **Default/Random:**
    1.  Create an identity matrix of size `(n_dims+1) x (n_dims+1)` [S1, unofficial].
    2.  Scale the matrix by `0.8` [S1, unofficial].
    3.  Repeat for `n_grids` grids [S1, unofficial].
    4.  Add Gaussian noise with standard deviation `0.05` to the top `n_dims` rows [S1, unofficial].
    5.  Set the last row's first `n_dims` elements to `0.0` and the last element to `1.0` [S1, unofficial].

*   **Small:**
    1.  Create an identity matrix of size `(n_dims+1) x (n_dims+1)` [S1, unofficial].
    2.  Scale the matrix by `8.0` [S1, unofficial].
    3.  Repeat for `n_grids` grids [S1, unofficial].
    4.  Add Gaussian noise with standard deviation `0.05` to the top `n_dims` rows [S1, unofficial].
    5.  Add uniform noise scaled by the diagonal elements to the translation part (last column, first `n_dims` rows) [S1, unofficial].
    6.  Set the last row's first `n_dims` elements to `0.0` and the last element to `1.0` [S1, unofficial].

*   **Large:**
    1.  Create an identity matrix of size `(n_dims+1) x (n_dims+1)` [S1, unofficial].
    2.  Scale the matrix by `0.8` [S1, unofficial].
    3.  Repeat for `n_grids` grids [S1, unofficial].
    4.  Add Gaussian noise with standard deviation `0.05` to the top `n_dims` rows [S1, unofficial].
    5.  Set the last row's first `n_dims` elements to `0.0` and the last element to `1.0` [S1, unofficial].

**Transformation Steps**

1.  **Global to Local Transformation:**
    *   Append a `1` to global coordinates `x` of shape `[batch, n_dims]` to get `x_hom` of shape `[batch, n_dims+1]` [S1, unofficial].
    *   Transpose `x_hom` to shape `[n_dims+1, batch]` [S1, unofficial].
    *   Multiply by transformation matrices `T` of shape `[n_grids, n_dims+1, n_dims+1]` using matrix multiplication: `res = matmul(T, x_hom)` [S1, unofficial].
    *   Result shape is `[n_grids, n_dims+1, batch]` [S1, unofficial].
    *   Transpose `res` to shape `[n_grids, batch, n_dims+1]` [S1, unofficial].
    *   Slice the last dimension to keep only the first `n_dims` elements, resulting in local coordinates `x_local` of shape `[n_grids, batch, n_dims]` [S1, unofficial].

2.  **Local to Global Inverse Transformation:**
    *   Compute the inverse of transformation matrices `T_inv` [S1, unofficial].
    *   Append a `1` to local coordinates `x_local` of shape `[batch, n_dims]` to get `x_local_hom` of shape `[batch, n_dims+1]` [S1, unofficial].
    *   Transpose `x_local_hom` to shape `[n_dims+1, batch]` [S1, unofficial].
    *   Multiply by `T_inv`: `res_inv = matmul(T_inv, x_local_hom)` [S1, unofficial].
    *   Transpose `res_inv` to shape `[n_grids, batch, n_dims+1]` [S1, unofficial].
    *   Slice to get global coordinates from local, shape `[n_grids, batch, n_dims]` [S1, unofficial].

3.  **Feature Density Computation:**
    *   Extract the top-left `n_dims x n_dims` submatrix `M_sub` from each transformation matrix `T` [S1, unofficial].
    *   Compute the determinant `det(M_sub)` for each grid [S1, unofficial].
    *   Compute coefficients: $coeffs = \frac{\det(M_{sub})}{(2\pi)^{n/2}}$ [S1, unofficial].
    *   Compute exponential term for transformed points $p$ (from step 1): $exps = \exp(-0.5 \sum_{i} p_i^{20})$ [S1, unofficial].
    *   Sum weighted coefficients: $density = \sum_{grids} coeffs \times exps$ [S1, unofficial].

4.  **Feature Sampling:**
    *   Reshape input `x` to `[grids, 1, 1, batch, dims]` to align with the sampling grid format [S1, unofficial].
    *   Use bilinear interpolation (`F.grid_sample` in PyTorch) with `align_corners=True` and `padding_mode='zeros'` [S1, unofficial].
    *   Flatten output to shape `[batch, grids * n_features]` [S1, unofficial].
    *   *Pitfall:* During training, use `x.detach()` for grid sampling to prevent gradients from flowing through the sampling operation back to the coordinate encoder, but use `x` during inference [S1, unofficial].

5.  **Decoding and Scaling:**
    *   If `requires_padded_feats` is true, pad features with `1.0` [S1, unofficial].
    *   Padding size is calculated as $16 \times \lceil \max(1, \frac{n_{grids} \times n_{features}}{16}) \rceil - n_{grids} \times n_{features}$ [S1, unofficial].
    *   Pass through a decoder MLP (e.g., TinyCUDANN or PyTorch `nn.Linear` with ReLU activations) [S1, unofficial].
    *   Scale output to volume range: $y = y_{raw} \times (volume_{max} - volume_{min}) + volume_{min}$ [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
from math import ceil

def initialize_feature_grids(n_grids, n_features, feat_grid_shape, device):
    """Initialize feature grids with uniform noise in [-0.0001, 0.0001]."""
    shape = (n_grids, n_features) + tuple(feat_grid_shape)
    grids = torch.rand(shape, dtype=torch.float32, device=device) * 0.0002 - 0.0001
    return grids

def initialize_transformation_matrices(n_grids, n_dims, init_mode, device):
    """Initialize transformation matrices based on mode."""
    T = torch.zeros(n_grids, n_dims + 1, n_dims + 1, dtype=torch.float32, device=device)
    
    for i in range(n_grids):
        T[i] = torch.eye(n_dims + 1, device=device)
        
        if init_mode == 'default':
            T[i] *= 0.8
            T[i][:n_dims, :] += torch.randn(n_dims, n_dims + 1, device=device) * 0.05
        elif init_mode == 'small':
            T[i] *= 8.0
            T[i][:n_dims, :] += torch.randn(n_dims, n_dims + 1, device=device) * 0.05
            diag_elements = torch.diag(T[i][:n_dims, :n_dims])
            uniform_noise = torch.rand(n_dims, 1, device=device) * diag_elements.unsqueeze(1)
            T[i][:n_dims, n_dims] += uniform_noise.squeeze()
        elif init_mode == 'large':
            T[i] *= 0.8
            T[i][:n_dims, :] += torch.randn(n_dims, n_dims + 1, device=device) * 0.05
        else:
            raise ValueError(f"Unknown init mode: {init_mode}")
            
        T[i][n_dims, :n_dims] = 0.0
        T[i][n_dims, n_dims] = 1.0
        
    return T

def transform_global_to_local(x, T):
    """
    x: [batch, n_dims]
    T: [n_grids, n_dims+1, n_dims+1]
    Returns: [n_grids, batch, n_dims]
    """
    batch_size = x.shape[0]
    n_dims = x.shape[1]
    
    x_hom = torch.cat([x, torch.ones(batch_size, 1, device=x.device)], dim=1)
    x_hom_T = x_hom.T
    res = torch.matmul(T, x_hom_T)
    res = res.transpose(1, 2)
    x_local = res[:, :, :n_dims]
    
    return x_local

def compute_feature_density(T, x_local):
    """
    T: [n_grids, n_dims+1, n_dims+1]
    x_local: [n_grids, batch, n_dims]
    Returns: density values [batch]
    """
    n_dims = x_local.shape[2]
    n_grids = T.shape[0]
    
    M_sub = T[:, :n_dims, :n_dims]
    det_M_sub = torch.linalg.det(M_sub)
    coeffs = det_M_sub / ((2 * torch.pi) ** (n_dims / 2))
    
    p_pow_20 = x_local ** 20
    sum_p_pow_20 = torch.sum(p_pow_20, dim=2)
    exps = torch.exp(-0.5 * sum_p_pow_20)
    
    density = torch.sum(coeffs.unsqueeze(1) * exps, dim=0)
    
    return density

def sample_features(grids, x_local, n_features, feat_grid_shape):
    """
    grids: [n_grids, n_features] + feat_grid_shape
    x_local: [n_grids, batch, n_dims]
    Returns: [batch, n_grids * n_features]
    """
    n_grids = grids.shape[0]
    batch_size = x_local.shape[1]
    
    grids_reshaped = grids.view(n_grids, n_features, *feat_grid_shape)
    x_grid = x_local.unsqueeze(2).unsqueeze(3)
    
    x_sample = x_grid.detach() if torch.is_grad_enabled() else x_grid
    
    sampled = F.grid_sample(
        grids_reshaped, 
        x_sample, 
        mode='bilinear', 
        padding_mode='zeros', 
        align_corners=True
    )
    
    sampled_flat = sampled.permute(4, 0, 1, 2, 3).reshape(batch_size, n_grids * n_features)
    
    return sampled_flat

def apmgsrn_forward(x, grids, T, n_features, feat_grid_shape, volume_min, volume_max, requires_padded_feats, decoder):
    """
    x: [batch, n_dims]
    grids: [n_grids, n_features] + feat_grid_shape
    T: [n_grids, n_dims+1, n_dims+1]
    decoder: MLP function
    Returns: [batch, 1] (scaled output)
    """
    n_dims = x.shape[1]
    
    x_local = transform_global_to_local(x, T)
    features = sample_features(grids, x_local, n_features, feat_grid_shape)
    
    if requires_padded_feats:
        n_total_feats = features.shape[1]
        padding_size = 16 * ceil(max(1, n_total_feats / 16)) - n_total_feats
        if padding_size > 0:
            padding = torch.ones(features.shape[0], padding_size, device=features.device)
            features = torch.cat([features, padding], dim=1)
            
    y_raw = decoder(features)
    y = y_raw * (volume_max - volume_min) + volume_min
    
    return y
```

## Operating characteristics
*   **Time Complexity:** Dominated by matrix multiplications for transformation ($O(n_{grids} \cdot batch \cdot n_{dims}^2)$) and grid sampling ($O(n_{grids} \cdot batch \cdot \text{sampling\_kernel\_size}^{n_{dims}})$) [S1, unofficial].
*   **Memory Complexity:** $O(n_{grids} \cdot n_{features} \cdot \prod \text{feat\_grid\_shape})$ for feature grids and $O(n_{grids} \cdot n_{dims}^2)$ for transformation matrices [S1, unofficial].
*   **Performance:** Models are highly compressed, achieving sizes around 280 KB compared to 3.7 GB for original data [S1, unofficial].
*   **Strengths:** Efficient storage and retrieval of high-dimensional data through learnable sparse grids [S1, unofficial].
*   **Limitations:** Potential for artifacts if grids are underparameterized or not properly initialized [S1, unofficial]. The use of `detach()` during training may hinder gradient flow to the coordinate encoder [S1, unofficial].
*   **When to use:** When dealing with large volumetric datasets that need to be compressed and learned efficiently [S1, unofficial].
*   **When not to use:** When high precision in coordinate gradients is critical during training, or when the scene complexity exceeds the capacity of the fixed grid shapes [S1, unofficial].

## Background
APMGSRN Grid Initialization and Transformation originates from the APMGSRN repository [S1, unofficial]. It is used in volume rendering and neural field representations, particularly for compressing large datasets like supernova simulations or asteroid data [S1, unofficial]. The method builds on the concept of affine grid generation but extends it to multiple grids with specific initialization strategies to improve convergence and reduce artifacts [S1, unofficial].

## Sources
[S1] anonymousvisuser1036/APMGSRN, https://github.com/anonymousvisuser1036/APMGSRN, fetched 2026-12-26 (unofficial)
