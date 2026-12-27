# Texture Acquisition for Point-Based Objects

Also called: Basis Function Determination, Texture Coefficient Computation

## Overview
Texture Acquisition for Point-Based Objects pre-computes texture coefficients $w_k$ and basis functions $r_k$ to define a continuous texture function for point-sampled geometry, addressing both per-point color objects and texture-mapped point-based objects [S1, unofficial]. It distinguishes itself from standard EWA filtering by optimizing coefficients to minimize the $L_2$ error between the point-based approximation and the source texture, yielding sharper approximations during magnification [S1, unofficial].

## How it works
**Inputs:**
* Point cloud data: positions $\mathbf{u}_k$ and, for per-point color, color samples $c_k$ [S1, unofficial].
* For texture mapping: source texture samples $c_i$ at locations $\mathbf{s}_i$, and a mapping function $\mathbf{t}(\mathbf{s})$ from texture space to object space [S1, unofficial].
* Sampling parameter $h$ (sidelength in object space) [S1, unofficial].

**Outputs:**
* Basis functions $r_k$ (Gaussian kernels) [S1, unofficial].
* Texture coefficients $w_k$ [S1, unofficial].

**Data Structures:**
* **Basis Functions:** Stored as Gaussian kernels defined by variance matrices $\mathbf{V}_k^r$ [S1, unofficial].
* **Coefficients:** Vector $\mathbf{w}$ of size equal to the number of points [S1, unofficial].

**Steps:**

1. **Determine Basis Functions:**
   Define $r_k$ as Gaussians with variance matrices $\mathbf{V}_k^r$ [S1, unofficial]. For a jittered grid sampling pattern with sidelength $h$ in object space, set:
   $$ \mathbf{V}_k^r = \begin{pmatrix} \frac{1}{h^2} & 0 \\ 0 & \frac{1}{h^2} \end{pmatrix} $$ [S1, unofficial].

2. **Compute Coefficients (Per-Point Color):**
   If the object has per-point color, normalize the basis functions $r_k$ to form a partition of unity (summing to one everywhere) [S1, unofficial]. Set the coefficients directly to the color samples:
   $$ w_k = c_k $$ [S1, unofficial].
   The continuous approximation is:
   $$ f_c(\mathbf{u}) = \sum_{k \in \mathbb{N}} c_k \hat{r}_k(\mathbf{u} - \mathbf{u}_k) = \sum_{k \in \mathbb{N}} c_k \frac{r_k(\mathbf{u} - \mathbf{u}_k)}{\sum_{j \in \mathbb{N}} r_j(\mathbf{u} - \mathbf{u}_j)} $$ [S1, unofficial],
   where $\hat{r}_k$ are the normalized basis functions [S1, unofficial].

3. **Compute Coefficients (Texture Mapping):**
   For explicit texture mapping, reconstruct the continuous texture function $c_c(\mathbf{s})$ from samples $c_i$ and locations $\mathbf{s}_i$ using a Gaussian reconstruction kernel $n(\mathbf{s})$ with unit variance:
   $$ c_c(\mathbf{s}) = \sum_i c_i n(\mathbf{s} - \mathbf{s}_i) = \sum_i c_i n_i(\mathbf{s}) $$ [S1, unofficial].
   Warp this function to object space using the mapping $\mathbf{u} = \mathbf{t}(\mathbf{s})$:
   $$ \tilde{f}_c(\mathbf{u}) = c_c(\mathbf{t}^{-1}(\mathbf{u})) = \sum_i c_i n_i(\mathbf{t}^{-1}(\mathbf{u})) $$ [S1, unofficial].
   Minimize the $L_2$ error functional to find optimal coefficients $\mathbf{w}$:
   $$ F(\mathbf{w}) = \|\tilde{f}_c(\mathbf{u}) - f_c(\mathbf{u})\|_{L_2}^2 = \|\sum_i c_i n_i(\mathbf{t}^{-1}(\mathbf{u})) - \sum_k w_k r_k(\mathbf{u} - \mathbf{u}_k)\|_{L_2}^2 $$ [S1, unofficial].
   Solve the resulting linear system $\mathbf{Rw} = \mathbf{c}$, where:
   $$ (\mathbf{R})_{kj} = \langle r_k, r_j \rangle $$ [S1, unofficial]
   $$ (\mathbf{c})_k = \sum_i c_i \langle r_k, n_i \circ \mathbf{t}^{-1} \rangle $$ [S1, unofficial].

4. **Rendering Normalization:**
   Do not normalize the basis functions during pre-computation for per-point color, as this creates rational functions that invalidate the resampling kernel derivation [S1, unofficial]. Instead, normalize the resampling kernels (warped and band-limited basis functions) during rendering [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_basis_functions(num_points, h):
    """
    Computes Gaussian basis functions for a jittered grid.
    Returns variance matrices V_k^r.
    """
    inv_h_sq = 1.0 / (h * h)
    V = np.zeros((num_points, 2, 2))
    V[:, 0, 0] = inv_h_sq
    V[:, 1, 1] = inv_h_sq
    return V

def compute_per_point_color_coefficients(colors):
    """
    For per-point color objects.
    Returns coefficients w_k = c_k.
    """
    return colors

def compute_texture_mapping_coefficients(texture_samples, texture_locs, 
                                         point_locs, basis_funcs, t_inv):
    """
    For texture-mapped point-based objects.
    Solves R w = c for coefficients w.
    """
    num_points = len(point_locs)
    num_tex_samples = len(texture_samples)
    
    # 1. Compute Matrix R: R_kj = <r_k, r_j>
    R = np.zeros((num_points, num_points))
    for k in range(num_points):
        for j in range(num_points):
            # Inner product of two Gaussians r_k and r_j.
            # Not given in the sources.
            R[k, j] = 0.0 
            
    # 2. Compute Vector c: c_k = sum_i c_i <r_k, n_i o t_inv>
    c = np.zeros(num_points)
    for k in range(num_points):
        sum_val = 0.0
        for i in range(num_tex_samples):
            # Inner product of basis function r_k and warped texture kernel n_i(t_inv(u)).
            # Not given in the sources.
            overlap = 0.0
            sum_val += overlap
        c[k] = sum_val
        
    # 3. Solve linear system R w = c
    w = np.linalg.solve(R, c)
    return w
```

**Parameters:**
* $h$: Sidelength of the jittered grid in object space. Can be globally given by acquisition or pre-computed as the maximum distance between points in a small neighborhood [S1, unofficial].
* Reconstruction kernel variance: Unit variance for regular textures [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Rational Functions:** Normalizing basis functions to form a partition of unity during pre-computation creates rational functions, which invalidates the derivation of the resampling kernel. The solution is to normalize the resampling kernels during rendering instead [S1, unofficial].
* **Orthonormality:** If basis functions are orthonormal ($\langle r_k, r_j \rangle = \delta_{kj}$), $\mathbf{R}$ becomes the identity matrix, simplifying the solution to $w_k = \sum_i c_i \langle r_k, n_i \circ \mathbf{t}^{-1} \rangle$, which matches EWA filtering [S1, unofficial].

## Operating characteristics
* **Complexity:** Not given in the sources.
* **Performance:** Optimized sampling produces sharper approximations during magnification compared to view-independent EWA [S1, unofficial].
* **Strengths:** Generalizes view-independent EWA; provides optimal $L_2$ approximation for texture mapping [S1, unofficial].
* **Limitations:** Requires pre-computation of the linear system; sensitive to the choice of basis function variance and sampling density [S1, unofficial].

## Background
This method was introduced in the context of Surface Splatting for point-based rendering [S1, unofficial]. It addresses the need for high-quality texture filtering on point-sampled geometry without explicit mesh reconstruction [S1, unofficial].

## Sources
[S1] Surface Splatting, https://dash.harvard.edu/bitstreams/7312037c-5324-6bd4-e053-0100007fdf3b/download, fetched 2026-11-05 (unofficial)
