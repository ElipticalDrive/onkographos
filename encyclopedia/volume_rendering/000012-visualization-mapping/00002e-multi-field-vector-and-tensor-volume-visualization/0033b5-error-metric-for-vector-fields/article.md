# Error Metric for Vector Fields

Also called: Ev(T), Vector Field Error Metric, Weighted Vector Field Error, Weighted Vector Field Error Metric, e_vec metric, maximum relative L∞ error norm

## Overview
This method quantifies the reconstruction or approximation error of a vector field to guide adaptive visualization traversal or evaluate compression accuracy [S1, S2, S3]. Unlike scalar fields where a single isovalue defines the feature of interest, vector fields require multiple parameters (magnitude, gradient, curl, divergence) to characterize their structure [S1, S2]. The method computes a weighted sum of individual error metrics for these derived quantities [S1, S2]. A variant for regular grids uses the maximum relative $L_\infty$ error across velocity components to evaluate reconstruction accuracy [S3].

## How it works
The method compares an exact vector field $\mathbf{F}$ with an approximation or reconstructed field $\mathbf{f}$ (or $\hat{\mathbf{F}}$) to produce a scalar error value [S1, S2, S3].

### Data Structures
1. **Vector Field Data**: Stored as vectors $\mathbf{F}(\mathbf{x}) = (F_1(\mathbf{x}), F_2(\mathbf{x}), F_3(\mathbf{x}))$ at sample points $\mathbf{x}$ [S1, S2]. In tetrahedral mesh contexts, values reside at vertices [S1, S2]. In regular grid contexts, values are stored in Cartesian components $\vec{u}, \vec{v}, \vec{w}$ [S3].
2. **Approximation Data**: The linearly interpolated vector field $\mathbf{f}(\mathbf{x})$ within a tetrahedron $T$, or the reconstructed field components $\hat{\vec{u}}, \hat{\vec{v}}, \hat{\vec{w}}$ from a compression scheme [S1, S2, S3].

### Definitions of Derived Fields
The method relies on four derived quantities from the vector field $\mathbf{F} = (F_1, F_2, F_3)$ [S1, S2]:
1. **Vector Magnitude**: $\|\mathbf{F}(\mathbf{x})\| = \sqrt{F_1^2 + F_2^2 + F_3^2}$.
2. **Gradient**: A tensor field defined as $\nabla \mathbf{F} = \left( \frac{\partial \mathbf{F}}{\partial x}, \frac{\partial \mathbf{F}}{\partial y}, \frac{\partial \mathbf{F}}{\partial z} \right)$ [S2]. The error metric uses the magnitude of this tensor field $\|\nabla \mathbf{F}\|$.
3. **Curl**: A vector field representing vorticity: $\text{curl } \mathbf{F} = \left( \frac{\partial F_3}{\partial y} - \frac{\partial F_2}{\partial z}, \frac{\partial F_1}{\partial z} - \frac{\partial F_3}{\partial x}, \frac{\partial F_2}{\partial x} - \frac{\partial F_1}{\partial y} \right)$ [S1, S2]. The error metric uses its magnitude $\|\text{curl } \mathbf{F}\|$.
4. **Divergence**: A scalar field representing expansion/compression: $\text{div } \mathbf{F} = \frac{\partial F_1}{\partial x} + \frac{\partial F_2}{\partial y} + \frac{\partial F_3}{\partial z}$ [S1, S2].

### Error Metric Formulas

#### 1. Tetrahedral Mesh Approach (Adaptive Visualization)
This approach computes the error over a tetrahedron $T$, where $|T|$ is the volume of $T$ [S1, S2].

**Magnitude Error ($\mathcal{E}_l(T)$):**
A user-defined specific vector magnitude $v_l$ is chosen, and a transformation function $g$ is applied [S1, S2]. The error is:
$$ \mathcal{E}_l(T) = \frac{1}{|T|} \sum_{\mathbf{x} \in T} \left( g(v_l - \|\mathbf{F}(\mathbf{x})\|) - g(v_l - \|\mathbf{f}(\mathbf{x})\|) \right)^2 $$
where $\mathbf{f}(\mathbf{x})$ denotes the vector at $\mathbf{x}$ linearly interpolated from the vector values at the vertices of $T$ [S1, S2].

**Gradient Error ($\mathcal{E}_\nabla(T)$):**
Defined analogously to $\mathcal{E}_l(T)$, but using the magnitudes of the gradient tensor fields $\|\nabla \mathbf{F}\|$ and $\|\nabla \mathbf{f}\|$, with a user-defined gradient magnitude parameter [S2].

**Curl Error ($\mathcal{E}_{\text{curl}}(T)$):**
Defined analogously to $\mathcal{E}_l(T)$, but using the magnitudes of the curl vector fields $\|\text{curl } \mathbf{F}\|$ and $\|\text{curl } \mathbf{f}\|$, with a user-defined curl magnitude parameter [S1, S2].

**Divergence Error ($\mathcal{E}_{\text{div}}(T)$):**
Defined analogously to the scalar field error metric $\mathcal{E}_s(T)$, comparing the divergence of the exact field $\text{div } \mathbf{F}$ and the interpolated field $\text{div } \mathbf{f}$ [S1, S2].

**Overall Vector Field Error ($\mathcal{E}_v(T)$):**
The total error is a weighted sum:
$$ \mathcal{E}_v(T) = a_1 \mathcal{E}_l(T) + a_2 \mathcal{E}_\nabla(T) + a_3 \mathcal{E}_{\text{curl}}(T) + a_4 \mathcal{E}_{\text{div}}(T) $$
where $a_1, a_2, a_3, a_4$ are user-defined weights [S1, S2].

#### 2. Regular Grid Approach (Compression Evaluation)
For regular grids, [S3] defines a single scalar metric $e_{vec}$ to quantify reconstruction accuracy using the maximum relative $L_\infty$ error norm across the three Cartesian velocity components $\vec{u}, \vec{v}, \vec{w}$. Let $\vec{u}, \vec{v}, \vec{w}$ be the original components and $\hat{\vec{u}}, \hat{\vec{v}}, \hat{\vec{w}}$ be the reconstructed components:
$$ e_{vec} = \max \left( \frac{\|\vec{u} - \hat{\vec{u}}\|_\infty}{\|\vec{u}\|_\infty}, \frac{\|\vec{v} - \hat{\vec{v}}\|_\infty}{\|\vec{v}\|_\infty}, \frac{\|\vec{w} - \hat{\vec{w}}\|_\infty}{\|\vec{w}\|_\infty} \right) $$

### Parameters
* **Weights ($a_1, \dots, a_4$)**: User-defined weights that determine the importance of magnitude, gradient, curl, and divergence [S1, S2]. In a tornado example, $a_2$ and $a_4$ were set to zero to focus only on magnitude and curl [S1].
* **Specific Magnitudes ($v_l$)**: User-chosen vector magnitude values for the magnitude and curl error terms [S1, S2]. In the tornado example, $v_l = 0.15$ was used for both, within a field range of 0.02 to 0.32 [S1].
* **Tolerance ($\epsilon$)**: A compression tolerance parameter for the grid method [S3]. It is iteratively adjusted until $e_{vec} \approx 10^{-4}$ [S3].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_vector_field_error_tetrahedral(exact_field, interpolated_field, sample_points, volume, weights, v_l, curl_v_l, grad_v_l, g=lambda x: x):
    """
    Computes the weighted error metric for a vector field over a tetrahedron.
    sample_points: list of 3D coordinates uniformly distributed within T [G]
    g: transformation function, typically identity for error calculation [S1, S2]
    """
    # 1. Magnitude Error El(T)
    sum_mag_error = 0.0
    for x in sample_points:
        F_exact = exact_field(x)
        f_interp = interpolated_field(x)
        mag_exact = math.sqrt(F_exact[0]**2 + F_exact[1]**2 + F_exact[2]**2)
        mag_interp = math.sqrt(f_interp[0]**2 + f_interp[1]**2 + f_interp[2]**2)
        sum_mag_error += (g(v_l - mag_exact) - g(v_l - mag_interp))**2
    E_l = sum_mag_error / volume
    
    # 2. Gradient Error E_grad(T)
    sum_grad_error = 0.0
    for x in sample_points:
        grad_F_exact = compute_gradient_tensor(exact_field, x)
        grad_f_interp = compute_gradient_tensor(interpolated_field, x)
        mag_grad_exact = math.sqrt(sum(val**2 for row in grad_F_exact for val in row))
        mag_grad_interp = math.sqrt(sum(val**2 for row in grad_f_interp for val in row))
        sum_grad_error += (g(grad_v_l - mag_grad_exact) - g(grad_v_l - mag_grad_interp))**2
    E_grad = sum_grad_error / volume
    
    # 3. Curl Error E_curl(T)
    sum_curl_error = 0.0
    for x in sample_points:
        curl_F_exact = compute_curl_vector(exact_field, x)
        curl_f_interp = compute_curl_vector(interpolated_field, x)
        mag_curl_exact = math.sqrt(curl_F_exact[0]**2 + curl_F_exact[1]**2 + curl_F_exact[2]**2)
        mag_curl_interp = math.sqrt(curl_f_interp[0]**2 + curl_f_interp[1]**2 + curl_f_interp[2]**2)
        sum_curl_error += (g(curl_v_l - mag_curl_exact) - g(curl_v_l - mag_curl_interp))**2
    E_curl = sum_curl_error / volume
    
    # 4. Divergence Error E_div(T)
    sum_div_error = 0.0
    for x in sample_points:
        div_F_exact = compute_divergence(exact_field, x)
        div_f_interp = compute_divergence(interpolated_field, x)
        sum_div_error += (g(div_F_exact) - g(div_f_interp))**2
    E_div = sum_div_error / volume
    
    # 5. Combine with weights
    a1, a2, a3, a4 = weights
    E_v = a1 * E_l + a2 * E_grad + a3 * E_curl + a4 * E_div
    return E_v

def compute_vector_field_error_grid(original_u, original_v, original_w, reconstructed_u, reconstructed_v, reconstructed_w):
    """
    Computes the maximum relative L-infinity error for vector field compression on a regular grid.
    """
    max_u_orig = max(abs(val) for val in original_u.flatten())
    max_v_orig = max(abs(val) for val in original_v.flatten())
    max_w_orig = max(abs(val) for val in original_w.flatten())
    
    max_u_err = max(abs(o - r) for o, r in zip(original_u.flatten(), reconstructed_u.flatten()))
    max_v_err = max(abs(o - r) for o, r in zip(original_v.flatten(), reconstructed_v.flatten()))
    max_w_err = max(abs(o - r) for o, r in zip(original_w.flatten(), reconstructed_w.flatten()))
    
    # Handle division by zero if max norm is 0 [G]
    rel_u = max_u_err / max_u_orig if max_u_orig != 0 else 0.0
    rel_v = max_v_err / max_v_orig if max_v_orig != 0 else 0.0
    rel_w = max_w_err / max_w_orig if max_w_orig != 0 else 0.0
    
    return max(rel_u, rel_v, rel_w)

def compute_gradient_tensor(field_func, x):
    h = 1e-5
    grad = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(3):
        for j in range(3):
            x_plus = list(x); x_plus[j] += h
            x_minus = list(x); x_minus[j] -= h
            F_plus = field_func(tuple(x_plus))
            F_minus = field_func(tuple(x_minus))
            grad[i][j] = (F_plus[i] - F_minus[i]) / (2 * h)
    return grad

def compute_curl_vector(field_func, x):
    h = 1e-5
    curl = [0.0, 0.0, 0.0]
    # curl_x = dF3/dy - dF2/dz
    x_p, x_m = list(x), list(x); x_p[1] += h; x_m[1] -= h
    dF3_dy = (field_func(tuple(x_p))[2] - field_func(tuple(x_m))[2]) / (2*h)
    x_p, x_m = list(x), list(x); x_p[2] += h; x_m[2] -= h
    dF2_dz = (field_func(tuple(x_p))[1] - field_func(tuple(x_m))[1]) / (2*h)
    curl[0] = dF3_dy - dF2_dz
    # curl_y = dF1/dz - dF3/dx
    x_p, x_m = list(x), list(x); x_p[2] += h; x_m[2] -= h
    dF1_dz = (field_func(tuple(x_p))[0] - field_func(tuple(x_m))[0]) / (2*h)
    x_p, x_m = list(x), list(x); x_p[0] += h; x_m[0] -= h
    dF3_dx = (field_func(tuple(x_p))[2] - field_func(tuple(x_m))[2]) / (2*h)
    curl[1] = dF1_dz - dF3_dx
    # curl_z = dF2/dx - dF1/dy
    x_p, x_m = list(x), list(x); x_p[0] += h; x_m[0] -= h
    dF2_dx = (field_func(tuple(x_p))[1] - field_func(tuple(x_m))[1]) / (2*h)
    x_p, x_m = list(x), list(x); x_p[1] += h; x_m[1] -= h
    dF1_dy = (field_func(tuple(x_p))[0] - field_func(tuple(x_m))[0]) / (2*h)
    curl[2] = dF2_dx - dF1_dy
    return curl

def compute_divergence(field_func, x):
    h = 1e-5
    div = 0.0
    x_p, x_m = list(x), list(x); x_p[0] += h; x_m[0] -= h
    dF1_dx = (field_func(tuple(x_p))[0] - field_func(tuple(x_m))[0]) / (2*h)
    x_p, x_m = list(x), list(x); x_p[1] += h; x_m[1] -= h
    dF2_dy = (field_func(tuple(x_p))[1] - field_func(tuple(x_m))[1]) / (2*h)
    x_p, x_m = list(x), list(x); x_p[2] += h; x_m[2] -= h
    dF3_dz = (field_func(tuple(x_p))[2] - field_func(tuple(x_m))[2]) / (2*h)
    return dF1_dx + dF2_dy + dF3_dz
```

### Edge Cases and Pitfalls
* **Zero Magnitude/Norm**: In the grid-based metric [S3], if the maximum norm of an original component is zero, the relative error is undefined; the implementation returns 0.0 [G].
* **Numerical Differentiation**: Computing gradient, curl, and divergence requires numerical differentiation, which introduces truncation error [S3]. This error should be smaller than the compression tolerance $\epsilon$ to avoid dominating the metric [G].
* **Weight Selection**: The choice of weights $a_1, \dots, a_4$ significantly impacts feature visibility; incorrect weights may hide important flow characteristics [S1].

## Subtopics

### [Motion Field Error (MFE)](15017-motion-field-error-mfe.md)
Motion Field Error (MFE) is a quantitative metric used to evaluate the accuracy of motion modeling in dynamic volume rendering, specifically within deformable Neural Radiance Fields (NeRFs) and particle-based dynamic models. It measures the average Euclidean-norm difference between two velocity fields over a region of interest, serving as a ground-truth validation for how well a model captures physically relevant dynamics. Unlike structural metrics such as PSNR or SSIM which assess visual fidelity, MFE isolates the temporal consistency and kinematic accuracy of the scene's motion. It distinguishes itself from other error metrics by focusing exclusively on the vector field of velocities rather than scalar intensity or color values.

## Operating characteristics
* **Time Complexity**: The tetrahedral method requires sampling points within each tetrahedron and computing derivatives for each sample, resulting in $O(N \cdot D)$ complexity where $N$ is the number of samples and $D$ is the cost of derivative computation [G]. The grid method performs element-wise operations across all points, yielding $O(N)$ complexity [G].
* **Memory Complexity**: The tetrahedral method requires storing vector field values at vertices and potentially precomputed terms $\gamma_0, \gamma_1, \gamma_2$ for efficient error calculation [S1]. The grid method requires storing the original and reconstructed fields [S3].
* **Strengths**: Provides a quantitative, multi-faceted view of vector field error, capturing magnitude, flow structure (curl), and expansion (divergence) [S1, S2]. The grid metric provides a direct scalar measure for compression evaluation [S3].
* **Limitations**: Requires user-defined weights and parameters ($v_l$), which can be subjective [S1]. Numerical differentiation introduces truncation errors [S3].
* **When to Use**: Use the tetrahedral method for adaptive visualization of unstructured vector fields where feature preservation is critical [S1, S2]. Use the regular grid metric to evaluate reconstruction accuracy for compression algorithms on structured vector fields [S3].

## Background
The error metric for vector fields was introduced in the context of adaptive multi-valued volume data visualization [S1, S2]. The work by Linsen, Hamann, and Joy (2003) and subsequent publications (2005) established the framework for defining individual error metrics for vector magnitude, gradient, curl, and divergence, and combining them into a weighted sum [S1, S2]. This approach addresses the lack of a single meaningful parameter (like isovalue) for vector fields [S1, S2]. The grid-based $L_\infty$ error metric is used in wavelet-based data compression for numerical simulations [S3].

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
[S3] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29
