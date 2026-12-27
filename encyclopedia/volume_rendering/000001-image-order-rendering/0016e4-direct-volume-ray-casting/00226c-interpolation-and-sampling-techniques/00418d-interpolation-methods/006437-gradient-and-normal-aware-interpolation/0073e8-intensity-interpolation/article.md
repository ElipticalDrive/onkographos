# Intensity Interpolation


## Overview
Intensity Interpolation is an anisotropic volume rendering technique that computes the lighting intensity at a sample position between two consecutive slices by linearly interpolating the pre-computed intensity values of the voxels in those slices, rather than interpolating density values and recalculating normals [S1]. It is designed specifically for medical volume datasets where the resolution in the axial plane is significantly higher than in the perpendicular direction, offering a speedup over conventional density interpolation methods without requiring extra memory for interpolated slices or long preprocessing times [S1]. It builds on [Gradient and Normal-Aware Interpolation](19068-gradient-and-normal-aware-interpolation.md) and differs from siblings such as [Gradient-Based Interpolation by Sample Splatting](9072-gradient-based-interpolation-by-sample-splatting.md), [Opacity-Weighted Trilinear Interpolation Volume Rendering](14920-opacity-weighted-trilinear-interpolation-volume-rendering.md), and [Color and Normal Weighted Interpolation](14922-color-and-normal-weighted-interpolation.md) by deferring lighting calculations to the interpolation step itself [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volume dataset with anisotropic resolution (high in-plane, low through-plane); original voxel intensities $I(v_k)$ and normal vectors $N(v_k)$ computed for all original voxels; a light vector $L$; lighting coefficients $K_a, K_d$; ambient intensity $I_a$ [S1].
*   **Output:** The interpolated intensity value $I(v_i)$ for a sample point $v_i$ located between two adjacent slices $k$ and $k+1$ [S1].

**Data Structures**
*   **Original Voxels:** Stored as a 3D grid [S1]. Each voxel $v_k$ contains a scalar density/intensity value and a pre-computed normal vector $N(v_k)$ [S1].
*   **Interpolation Weight:** A scalar $m \in [0, 1]$ representing the relative position of the sample $v_i$ between slice $k$ and slice $k+1$ [S1].

**Numbered Steps**
1.  **Pre-computation:** For every original voxel $v_k$ in the volume, compute the normal vector $N(v_k)$ and the intensity value $I(v_k)$ using the lighting model [S1]. The normal calculation is only performed on the original voxels [S1].
    *   $I(v_k) = K_a I_a + K_d (L \cdot N(v_k))$ [S1].
2.  **Sample Positioning:** Identify a sample point $v_i$ lying between two adjacent slices $k$ and $k+1$ [S1]. Determine the interpolation weight $m$, which divides the distance between the slices such that $v_i$ is at fraction $m$ from slice $k$ and $1-m$ from slice $k+1$ [S1].
3.  **Intensity Interpolation:** Calculate the intensity $I(v_i)$ at the sample position by linearly interpolating the pre-computed intensities of the voxels in the two adjacent slices [S1]:
    $$I(v_i) = I(v_k)(1 - m) + I(v_{k+1})m$$ [S1].

**Formulas**
The core formula for intensity interpolation is:
$$I(v_i) = I(v_k)(1 - m) + I(v_{k+1})m$$
where:
*   $I(v_k)$ is the intensity of the voxel in slice $k$ [S1].
*   $I(v_{k+1})$ is the intensity of the voxel in slice $k+1$ [S1].
*   $m$ is the interpolation weight ($0 \le m \le 1$) [S1].

The method relies on the linearity of the diffuse lighting equation [S1]. Substituting the lighting model $I(v) = K_a I_a + K_d (L \cdot N(v))$ into the interpolation formula proves that the interpolated intensity is equivalent to calculating intensity from an interpolated normal vector $\tilde{N}(v_i)$:
$$
\begin{aligned}
I(v_i) &= (K_a I_a + K_d (L \cdot N(v_k)))(1 - m) + (K_a I_a + K_d (L \cdot N(v_{k+1})))m \\
&= K_a I_a (1 - m + m) + K_d L \cdot (N(v_k)(1 - m) + N(v_{k+1})m) \\
&= K_a I_a + K_d (L \cdot \tilde{N}(v_i))
\end{aligned}
$$
where the interpolated normal vector along the Z-axis is:
$$\tilde{N}_Z(v_i) = N_Z(v_k)(1 - m) + N_Z(v_{k+1})m$$ [S1].

In contrast, the conventional method calculates the normal using density differences from multiple samples:
$$N_Z(v_i) = \frac{2(d(v_{k+1}) - d(v_k))}{\lambda} \quad \text{or} \quad \frac{(d(v_{k+1}) - d(v_{k-1}))(1 - m) + (d(v_{k+2}) - d(v_k))m}{2\lambda}$$
where $d$ is density and $\lambda$ is a scaling factor (Not given in the sources.) [S1].

**Parameters**
*   $m$: Interpolation weight, $0 \le m \le 1$. Represents the position of $v_i$ between $v_k$ and $v_{k+1}$ [S1].
*   $K_a$: Ambient reflection coefficient [S1].
*   $I_a$: Ambient-light intensity [S1].
*   $K_d$: Diffuse-reflection coefficient [S1].
*   $L$: Light vector [S1].

**Pitfalls**
*   **Overblurring:** The method may cause overblurring in high-frequency areas [S1]. This is noted as a limitation, with the authors stating they were extending the approach to avoid this issue [S1].
*   **Anisotropy Assumption:** The method assumes that the primary variation of interest is along the Z-axis (between slices) and that interpolation within the high-resolution axial plane is handled separately or is less critical for the intensity calculation logic described [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_normal(density_grid, x, y, z, spacing):
    # Sources do not specify normal computation method; using standard central differences [G].
    dx = (density_grid[x + 1, y, z] - density_grid[x - 1, y, z]) / (2.0 * spacing[0])
    dy = (density_grid[x, y + 1, z] - density_grid[x, y - 1, z]) / (2.0 * spacing[1])
    dz = (density_grid[x, y, z + 1] - density_grid[x, y, z - 1]) / (2.0 * spacing[2])
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length == 0:
        return (0.0, 0.0, 1.0)
    return (dx/length, dy/length, dz/length)

def precompute_voxel_data(density_grid, x, y, z, spacing, K_a, I_a, K_d, L):
    """Pre-compute intensity and normal for an original voxel [S1]."""
    N_v = compute_normal(density_grid, x, y, z, spacing)
    dot_product = L[0]*N_v[0] + L[1]*N_v[1] + L[2]*N_v[2]
    I_v = K_a * I_a + K_d * dot_product
    return I_v, N_v

def compute_intensity_interpolation(I_v_k, I_v_k_plus_1, m):
    """Linearly interpolate intensity between two slices [S1]."""
    return I_v_k * (1.0 - m) + I_v_k_plus_1 * m

def render_sample(v_i_z, slice_k, slice_k_plus_1, m, K_a, I_a, K_d, L, spacing):
    # Step 1: Pre-compute for original voxels in adjacent slices
    I_v_k, N_v_k = precompute_voxel_data(slice_k, v_i_z.x, v_i_z.y, v_i_z.z, spacing, K_a, I_a, K_d, L)
    I_v_k1, N_v_k1 = precompute_voxel_data(slice_k_plus_1, v_i_z.x, v_i_z.y, v_i_z.z, spacing, K_a, I_a, K_d, L)
    # Step 2 & 3: Interpolate intensity
    return compute_intensity_interpolation(I_v_k, I_v_k1, m)
```

## Operating characteristics
*   **Time Complexity:** Faster than conventional density interpolation methods because it avoids computing density values and normal vectors for every interpolated sample [S1].
*   **Memory Complexity:** Requires storage equivalent to the original voxel data (e.g., 71.8 MB for airway data in tests), which is significantly less than pre-interpolation methods (P-Interp, 240.8 MB) and equal to real-time interpolation methods (R-Interp) [S1].
*   **Measured Performance:** On an 800 MHz Pentium III PC with 512 MB RAM, the method achieved a 1.46x speedup over R-Interp with 0.6M samples, 1.68x with 8.1M samples, and 1.83x with 13.3M samples [S1]. For airway data, the average rendering time was 1108 ms, compared to 1486 ms for P-Interp and 1513 ms for R-Interp [S1].
*   **Strengths:** No long preprocessing time; no extra memory for interpolated slices; faster rendering than R-Interp and P-Interp; smoother images due to referencing fewer samples for normal calculation compared to conventional methods [S1].
*   **Limitations:** Potential overblurring in high-frequency areas [S1].
*   **When to use:** Medical applications with anisotropic volume datasets where axial resolution is higher than perpendicular resolution [S1].
*   **When not to use:** When high-frequency detail preservation is critical and the overblurring artifact is unacceptable [S1].

## Background
*   **Origin:** Proposed by T. Kim, Y. Shin (Seoul National University), and B. Shin (Inha University) [S1].
*   **Paper:** "Anisotropic Volume Rendering Using Intensity Interpolation," published in the proceedings of Pacific Graphics 2003 (doi: 10.1007/3-540-45468-3_163) [S1].
*   **Context:** The method addresses the inefficiency of standard volume rendering techniques when applied to anisotropic data, which is common in medical imaging (e.g., CT scans with thin slices) [S1].

## Sources
[S1] Anisotropic Volume Rendering Using Intensity Interpolation, https://doi.org/10.1007/3-540-45468-3_163, fetched 2026-10-26
