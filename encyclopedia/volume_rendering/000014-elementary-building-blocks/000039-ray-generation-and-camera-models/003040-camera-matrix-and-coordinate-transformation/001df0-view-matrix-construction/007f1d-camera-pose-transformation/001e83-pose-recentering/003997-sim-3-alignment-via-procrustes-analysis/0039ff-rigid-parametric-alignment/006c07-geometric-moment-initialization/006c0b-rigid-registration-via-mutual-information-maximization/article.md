# Rigid Registration via Mutual Information Maximization

Also called: LPS to RAS transform mapping, Local Rigid Registration with Mattes Mutual Information, MI-based rigid registration, Rigid registration

## Overview
This method performs 3D/3D monomodal intra-subject rigid registration of medical volumes (specifically renal MRI), assuming the organ remains rigid during the acquisition window [S1, unofficial]. It aligns a moving volume to a fixed reference by maximizing Mutual Information, optimized via Downhill Simplex [S1, unofficial] or RegularStepGradientDescent [S2, unofficial], building on [Geometric Moment Initialization](20995-geometric-moment-initialization.md) to avoid local extrema [S1, unofficial]. It relies on joint probability distributions and entropy-based formulations rather than linear intensity assumptions, making it robust for non-linear relationships [G].

## How it works
**Inputs:**
1.  **Fixed Volume ($V_f$):** Reference 3D volume [S2, unofficial].
2.  **Moving Volume ($V_m$):** Target 3D volume to be aligned to $V_f$ [S2, unofficial].
3.  **Initial Transform ($T_0$):** 6-parameter rigid transform (3 translation, 3 rotation) initialized by [Geometric Moment Initialization](20995-geometric-moment-initialization.md) [S1, unofficial].

**Outputs:**
1.  **Optimized Transform ($T_{opt}$):** Rigid transformation matrix mapping $V_m$ to $V_f$ space [S2, unofficial].
2.  **Resampled Volume ($V_{resampled}$):** $V_m$ resampled onto the grid of $V_f$ using $T_{opt}$ [S2, unofficial].

**Data Structures:**
*   **Joint Histogram ($H$):** 2D histogram storing counts of voxel intensity pairs [S1, unofficial].
    *   Layout: 2D array of size $N_{bins} \times N_{bins}$.
    *   $N_{bins}$: Number of bins per axis (typically 48 for Mattes MI [S2, unofficial] or 64 for standard MI [S1, unofficial]).
    *   Values: Integer counts of overlapping voxel pairs.
*   **Transform Parameters ($\theta$):** Vector of 6 floats $[t_x, t_y, t_z, r_x, r_y, r_z]$ [S1, unofficial].

**Steps:**

1.  **Input Validation:**
    *   Verify $V_f$ and $V_m$ are 3D volumes [S2, unofficial].
    *   Verify minimum dimension $\ge 12$ [S2, unofficial].
    *   Verify all voxel values are finite ($\infty, -\infty, NaN$ are invalid) [S2, unofficial].
    *   Verify standard deviation of voxel values $> 10^{-6}$ [S2, unofficial].
    *   If validation fails, abort registration [S2, unofficial].

2.  **Initialization:**
    *   Compute initial transform $T_0$ using geometric moments [S1, unofficial].
    *   Cast volumes to `float32` precision [S2, unofficial].

3.  **Similarity Metric Calculation (Mutual Information):**
    *   Apply current transform $T$ to $V_m$ to define the spatial overlap region with $V_f$ [S1, unofficial].
    *   **Sampling:** To reduce computational cost, sample a fraction of voxels (e.g., 0.12% or 0.0012) using a fixed seed (e.g., 42) [S2, unofficial].
    *   **Histogram Construction:**
        *   Normalize intensity ranges to $[0, 1]$ or use fixed bin edges [G].
        *   Populate 2D joint histogram $H$ of size $B \times B$ (where $B$ is bins per axis) [S1, unofficial].
        *   Use partial volume assignment if intensity falls between bin centers [S1, unofficial].
    *   **Probability Estimation:**
        *   Compute joint probability $P(i, j) = H(i, j) / \sum_{k,l} H(k, l)$ [S1, unofficial].
        *   Compute marginal probabilities:
            $$ P_f(i) = \sum_j P(i, j) $$
            $$ P_m(j) = \sum_i P(i, j) $$
    *   **MI Calculation:**
        $$ MI = \sum_{i,j} P(i, j) \log \left( \frac{P(i, j)}{P_f(i) P_m(j)} \right) $$
        *   Handle $\log(0)$ by ignoring terms where $P(i, j) = 0$ [G].

4.  **Optimization:**
    *   **Method A (Downhill Simplex):**
        *   Use the initial parameters $\theta_0$ from geometric moments [S1, unofficial].
        *   Maximize MI using the Downhill Simplex algorithm [S1, unofficial].
        *   This method is robust to local minima but requires good initialization [S1, unofficial].
    *   **Method B (RegularStepGradientDescent):**
        *   Initialize transform using CenteredTransformInitializer with Euler3DTransform and GEOMETRY strategy [S2, unofficial].
        *   Parameters:
            *   Learning Rate: 2.0 [S2, unofficial].
            *   Minimum Step: 0.015 [S2, unofficial].
            *   Max Iterations: 180 per level [S2, unofficial].
            *   Relaxation Factor: 0.5 [S2, unofficial].
            *   Gradient Tolerance: $10^{-6}$ [S2, unofficial].
        *   Scale updates from physical units [S2, unofficial].

5.  **Multi-Resolution Strategy:**
    *   Apply multi-resolution with shrink factors $[4, 2, 1]$ and smoothing sigmas $[2, 1, 0]$ in physical units [S2, unofficial].
    *   Register at coarsest level (shrink 4) using $T_0$ [S2, unofficial].
    *   Pass optimized transform to next level (shrink 2), then finest (shrink 1) [S2, unofficial].

6.  **Coordinate System Conversion (If applicable):**
    *   If using ITK (LPS coordinate system) and outputting to NIfTI (RAS coordinate system):
        *   Convert the fixed-to-moving transform matrix $M_{ITK}$ to $M_{NIfTI}$ [S2, unofficial].
        *   Apply flip to diagonal: $M_{NIfTI} = M_{ITK} \times \text{diag}([-1, -1, 1, 1])$ [S2, unofficial].
        *   Adjust origin and axis transformation accordingly [S2, unofficial].

7.  **Result Validation:**
    *   Verify $T_{opt}$ and final MI value are finite [S2, unofficial].
    *   Resample a binary mask of ones from $V_m$ to $V_f$ space using nearest-neighbor interpolation [S2, unofficial].
    *   Compute mean overlap between resampled mask and $V_f$'s valid region [S2, unofficial].
    *   If overlap $< 0.25$, raise error (registration failed due to insufficient overlap) [S2, unofficial].

8.  **Resampling:**
    *   Resample $V_m$ to $V_f$ grid using linear interpolation and $T_{opt}$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np
from scipy.optimize import minimize

def rigid_registration_mi(fixed_vol, moving_vol, initial_transform, 
                          num_bins=48, sampling_percentage=0.0012, 
                          seed=42, optimizer='gradient_descent'):
    # 1. Input Validation
    if fixed_vol.ndim != 3 or moving_vol.ndim != 3:
        raise ValueError("Volumes must be 3D")
    if min(fixed_vol.shape) < 12 or min(moving_vol.shape) < 12:
        raise ValueError("Minimum dimension must be >= 12")
    if not np.isfinite(fixed_vol).all() or not np.isfinite(moving_vol).all():
        raise ValueError("All voxel values must be finite")
    if np.std(fixed_vol) < 1e-6 or np.std(moving_vol) < 1e-6:
        raise ValueError("Standard deviation must be > 1e-6")

    fixed_vol = fixed_vol.astype(np.float32)
    moving_vol = moving_vol.astype(np.float32)

    # 2. Define MI Metric Function
    def compute_mi(transform_matrix, fixed, moving, bins, sample_frac, rng):
        # Apply transform to moving volume coordinates to find overlap
        transformed_moving = resample_volume(moving, transform_matrix, fixed.shape, mode='linear')
        
        valid_mask = np.isfinite(fixed) & np.isfinite(transformed_moving)
        if not np.any(valid_mask):
            return -np.inf
        
        num_samples = int(np.sum(valid_mask) * sample_frac)
        if num_samples == 0:
            return -np.inf
            
        indices = np.where(valid_mask)
        flat_indices = np.ravel_multi_index(indices, fixed.shape)
        rng.shuffle(flat_indices)
        selected_indices = flat_indices[:num_samples]
        
        f_vals = fixed.flat[selected_indices]
        m_vals = transformed_moving.flat[selected_indices]
        
        # Normalize intensities to [0, 1] for binning [G]
        f_min, f_max = np.min(f_vals), np.max(f_vals)
        m_min, m_max = np.min(m_vals), np.max(m_vals)
        if f_max == f_min: f_max = f_min + 1e-6
        if m_max == m_min: m_max = m_min + 1e-6
        
        f_norm = (f_vals - f_min) / (f_max - f_min)
        m_norm = (m_vals - m_min) / (m_max - m_min)
        
        f_bins = np.clip((f_norm * (bins - 1)).astype(int), 0, bins - 1)
        m_bins = np.clip((m_norm * (bins - 1)).astype(int), 0, bins - 1)
        
        joint_hist = np.zeros((bins, bins), dtype=np.int32)
        for i, j in zip(f_bins, m_bins):
            joint_hist[i, j] += 1
            
        total = np.sum(joint_hist)
        if total == 0:
            return -np.inf
        p_joint = joint_hist / total
        
        p_f = np.sum(p_joint, axis=1)
        p_m = np.sum(p_joint, axis=0)
        
        mi = 0.0
        for i in range(bins):
            for j in range(bins):
                if p_joint[i, j] > 0 and p_f[i] > 0 and p_m[j] > 0:
                    mi += p_joint[i, j] * np.log(p_joint[i, j] / (p_f[i] * p_m[j]))
        return mi

    rng = np.random.default_rng(seed)
    
    if optimizer == 'simplex':
        def objective(params):
            T = euler_to_matrix(params[:3], params[3:])
            T_combined = T @ initial_transform
            return -compute_mi(T_combined, fixed_vol, moving_vol, num_bins, sampling_percentage, rng)
            
        # [Comment: The sources do not give the geometric moment initialization algorithm details.]
        initial_params = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] 
        
        result = minimize(objective, initial_params, method='Nelder-Mead')
        optimized_params = result.x
        
    elif optimizer == 'gradient_descent':
        # [Comment: The sources do not give the geometric moment initialization algorithm details.]
        current_params = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        learning_rate = 2.0
        min_step = 0.015
        max_iter = 180
        relaxation = 0.5
        tol = 1e-6
        
        best_mi = -np.inf
        best_params = current_params
        
        for level_shrink in [4, 2, 1]:
            f_res = downsample(fixed_vol, level_shrink)
            m_res = downsample(moving_vol, level_shrink)
            
            for i in range(max_iter):
                # [Comment: The sources do not give the gradient computation method.]
                grad = compute_mi_gradient(current_params, f_res, m_res, num_bins, sampling_percentage, rng)
                
                step = learning_rate * grad
                if np.linalg.norm(step) < min_step:
                    break
                    
                current_params = current_params - step * relaxation
                
                T = euler_to_matrix(current_params[:3], current_params[3:])
                T_combined = T @ initial_transform
                current_mi = compute_mi(T_combined, f_res, m_res, num_bins, sampling_percentage, rng)
                
                if current_mi > best_mi:
                    best_mi = current_mi
                    best_params = current_params
                    
                if np.linalg.norm(grad) < tol:
                    break
                    
        optimized_params = best_params

    optimized_transform = euler_to_matrix(optimized_params[:3], optimized_params[3:]) @ initial_transform
    
    mask_moving = np.ones_like(moving_vol)
    resampled_mask = resample_volume(mask_moving, optimized_transform, fixed_vol.shape, mode='nearest')
    overlap = np.mean(resampled_mask * np.isfinite(fixed_vol))
    
    if overlap < 0.25:
        raise RuntimeError("Insufficient overlap (< 0.25). Registration failed.")
        
    resampled_vol = resample_volume(moving_vol, optimized_transform, fixed_vol.shape, mode='linear')
    
    return optimized_transform, resampled_vol

def euler_to_matrix(tx, ty, tz, rx, ry, rz):
    Rx = np.array([
        [1, 0, 0, 0],
        [0, math.cos(rx), -math.sin(rx), 0],
        [0, math.sin(rx), math.cos(rx), 0],
        [0, 0, 0, 1]
    ])
    Ry = np.array([
        [math.cos(ry), 0, math.sin(ry), 0],
        [0, 1, 0, 0],
        [-math.sin(ry), 0, math.cos(ry), 0],
        [0, 0, 0, 1]
    ])
    Rz = np.array([
        [math.cos(rz), -math.sin(rz), 0, 0],
        [math.sin(rz), math.cos(rz), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    T = np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ])
    return T @ Rz @ Ry @ Rx

def resample_volume(volume, transform_matrix, output_shape, mode='linear'):
    x = np.arange(output_shape[0])
    y = np.arange(output_shape[1])
    z = np.arange(output_shape[2])
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = np.stack([X.ravel(), Y.ravel(), Z.ravel(), np.ones_like(X.ravel())], axis=1)
    inv_transform = np.linalg.inv(transform_matrix)
    input_coords = (inv_transform @ coords.T).T
    ix = input_coords[:, 0]
    iy = input_coords[:, 1]
    iz = input_coords[:, 2]
    ix = np.clip(ix, 0, volume.shape[0] - 1)
    iy = np.clip(iy, 0, volume.shape[1] - 1)
    iz = np.clip(iz, 0, volume.shape[2] - 1)
    if mode == 'nearest':
        ix = np.round(ix).astype(int)
        iy = np.round(iy).astype(int)
        iz = np.round(iz).astype(int)
        resampled = volume[ix, iy, iz]
    elif mode == 'linear':
        resampled = trilinear_interpolate(volume, ix, iy, iz)
    else:
        raise ValueError("Mode must be 'nearest' or 'linear'")
    return resampled.reshape(output_shape)

def trilinear_interpolate(volume, x, y, z):
    # [G] Standard trilinear interpolation: interpolate along x, then y, then z
    # using floor and ceil coordinates and weights.
    x0, x1 = np.floor(x).astype(int), np.ceil(x).astype(int)
    y0, y1 = np.floor(y).astype(int), np.ceil(y).astype(int)
    z0, z1 = np.floor(z).astype(int), np.ceil(z).astype(int)
    wx, wy, wz = x - x0, y - y0, z - z0
    # Clip indices to volume bounds
    x0 = np.clip(x0, 0, volume.shape[0]-1)
    x1 = np.clip(x1, 0, volume.shape[0]-1)
    y0 = np.clip(y0, 0, volume.shape[1]-1)
    y1 = np.clip(y1, 0, volume.shape[1]-1)
    z0 = np.clip(z0, 0, volume.shape[2]-1)
    z1 = np.clip(z1, 0, volume.shape[2]-1)
    c000 = volume[x0, y0, z0]
    c100 = volume[x1, y0, z0]
    c010 = volume[x0, y1, z0]
    c110 = volume[x1, y1, z0]
    c001 = volume[x0, y0, z1]
    c101 = volume[x1, y0, z1]
    c011 = volume[x0, y1, z1]
    c111 = volume[x1, y1, z1]
    c00 = c000 * (1-wx) + c100 * wx
    c01 = c010 * (1-wx) + c110 * wx
    c10 = c001 * (1-wx) + c101 * wx
    c11 = c011 * (1-wx) + c111 * wx
    c0 = c00 * (1-wy) + c01 * wy
    c1 = c10 * (1-wy) + c11 * wy
    return c0 * (1-wz) + c1 * wz

def downsample(volume, factor):
    # [G] Average pooling or simple strided slicing
    return volume[::factor, ::factor, ::factor]

def compute_mi_gradient(params, fixed, moving, bins, sample_frac, rng):
    # [Comment: The sources do not give the gradient computation method.]
    return np.zeros(6)
```

## Subtopics

### [Similarity Measures for Volume Registration](23318-similarity-measures-for-volume-registration.md)
Defines metrics like Correlation, Normalized MI, and Tsallis Entropy. Choose MI when intensity relationships are non-linear or monomodal but intensity shifts occur. Choose Correlation for linear intensity relationships.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot B^2)$ per iteration, where $N$ is the number of sampled voxels and $B$ is the number of bins. Multi-resolution reduces $N$ significantly at coarse levels [S2, unofficial].
*   **Memory Complexity:** $O(B^2)$ for the joint histogram. $O(V)$ for storing volumes [S1, unofficial].
*   **Performance:** On synthetic renal data (0.65 mm resolution), max translation error $< 0.08$ mm and max rotation error $< 0.1^\circ$ [S1, unofficial].
*   **Strengths:** Robust to intensity non-linearities; effective for monomodal 3D/3D registration [S1, unofficial].
*   **Limitations:** Sensitive to initialization (requires geometric moments or similar) to avoid local minima [S1, unofficial].
*   **When to use:** Intra-subject rigid registration of organs (e.g., kidneys) where shape is preserved but position changes [S1, unofficial].
*   **When not to use:** Deformable registration, inter-subject registration with large intensity differences, or volumes with constant intensity [S2, unofficial].

## Background
Originated in medical image analysis for renal volume registration in preoperative planning systems [S1, unofficial]. The method assumes renal rigidity during short acquisition windows (20-30 minutes) [S1, unofficial]. It was evaluated against other similarity measures (Correlation, Normalized MI, Correlation Ratio, Tsallis Entropy) and found MI to be superior for monomodal renal data [S1, unofficial]. Implementation details often use ITK/SimpleITK for optimization and resampling [S2, unofficial].

## Sources
[S1] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
[S2] lev1nson/OpenMRI, https://github.com/lev1nson/OpenMRI, fetched 2026-10-26 (unofficial)
