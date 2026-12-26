# Lightweight Profiling

Also called: Mesh-assisted NeRF Profiling Model, Polynomial-based Size and Quality Prediction

## Overview
Lightweight Profiling is a white-box model that predicts the representation data size and rendering quality of mesh-assisted Neural Radiance Fields (NeRFs) for specific configurations without training the network [S1]. It solves the problem of high computational cost in configuration search by providing an analytical approximation of performance metrics, avoiding the significant time and resource costs associated with full network training [S1]. It differs from black-box profiling models (e.g., neural networks) by using explicit polynomial functions derived from rendering knowledge, and it differs from its parent [FastNeRF Cache Size Estimation](11428-fastnerf-cache-size-estimation.md) by focusing on mesh-assisted NeRFs (like mobile-NeRF) where geometry and texture knobs are decoupled from the MLP [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two configuration knobs:
    *   $g$: Number of voxel grids allocated for each axis in the 3D voxel grid representation (geometry knob) [S1].
    *   $p$: One-dimensional size of the texture image allocated for each quad face (texture knob, $p \times p$ pixels) [S1].
*   **Outputs:**
    *   $S$: Total data size (memory load) [S1].
    *   $Q$: Rendering quality metric, specifically SSIM (Structural Similarity Index Measure) [S1].

**Data Structures:**
The model consists of two polynomial functions, $f_s$ and $f_q$, parameterized by a set of coefficients $\theta = \{m, a, b, k, a', b'\}$ [S1]. These coefficients are determined via curve fitting [S1].

**Formulas:**
The size $S$ and quality $Q$ are calculated as follows [S1]:

$$
S = f_s(g, p) = \frac{m}{3}(g + a)^3 \cdot (p + b)^2
$$

$$
Q = f_q(g, p) = k \cdot (g + a')^3 \cdot (p + b')^2
$$

Where:
*   $m, a, b$ are constants for the size model [S1].
*   $k, a', b'$ are constants for the quality model [S1].
*   The exponent 3 on the geometry term $(g+a)$ reflects the 3D nature of the voxel grid [S1].
*   The exponent 2 on the texture term $(p+b)$ reflects the 2D nature of the texture image [S1].
*   The MLP size is excluded from $S$ as it is negligible (a few KB) and has poor compatibility with commercial rendering engines when quantized [S1].

**Parameters and Typical Values:**
*   **Quality Metric $Q$:** SSIM, evaluating luminance, contrast, and structure [S1].
*   **Size Metric $S$:** Total data size in bytes or KB [S1].
*   **Knob $g$:** Integer, number of voxels per axis [S1].
*   **Knob $p$:** Integer, texture resolution per face [S1].
*   **Coefficients:** Not given in the sources. They are determined by curve fitting on sampled data [S1].

**Sampling Strategy for Curve Fitting:**
To minimize the number of sampling points required to fit the coefficients $\theta$, a variable step-size searching strategy is used [S1]:
1.  Select $g$ values using a step size of $2 \cdot g'$, where $g'$ is the value of the previous sample point [S1].
2.  For each selected $g$, select three distinct $p$ values: the maximum, minimum, and midpoint of the valid patch size range [S1].
3.  Pair each $g$ with these three $p$ values to generate sample points [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fit_profiling_models(sample_points):
    """
    Fits the coefficients for the size and quality polynomial models.
    
    Args:
        sample_points: List of tuples (g, p, S_true, Q_true) obtained from 
                       actual rendering/training of mesh-assisted NeRFs.
                       
    Returns:
        theta_s: Coefficients (m, a, b) for the size model.
        theta_q: Coefficients (k, a_prime, b_prime) for the quality model.
    """
    g_vals = [pt[0] for pt in sample_points]
    p_vals = [pt[1] for pt in sample_points]
    S_vals = [pt[2] for pt in sample_points]
    Q_vals = [pt[3] for pt in sample_points]
    
    # Fit Size Model: S = (m/3) * (g + a)^3 * (p + b)^2
    def size_residual(theta, g, p, S):
        m, a, b = theta
        return (m / 3.0) * (g + a)**3 * (p + b)**2 - S

    # Initial guess for size coefficients [G: Placeholder values, actual values depend on dataset]
    theta_s = solve_nonlinear_least_squares(size_residual, [1000.0, 0.0, 0.0], g_vals, p_vals, S_vals)
    
    # Fit Quality Model: Q = k * (g + a')^3 * (p + b')^2
    def quality_residual(theta, g, p, Q):
        k, a_prime, b_prime = theta
        return k * (g + a_prime)**3 * (p + b_prime)**2 - Q

    # Initial guess for quality coefficients [G: Placeholder values]
    theta_q = solve_nonlinear_least_squares(quality_residual, [0.5, 0.0, 0.0], g_vals, p_vals, Q_vals)
    
    return theta_s, theta_q

def solve_nonlinear_least_squares(residual_func, initial_theta, g_vals, p_vals, target_vals):
    """Standard iterative solver for non-linear least squares [G]."""
    theta = list(initial_theta)
    lr = 0.01
    for _ in range(1000):
        grad = [0.0] * len(theta)
        for g, p, target in zip(g_vals, p_vals, target_vals):
            pred = residual_func(theta, g, p, target)
            for i in range(len(theta)):
                h = 1e-5
                theta_plus = list(theta)
                theta_plus[i] += h
                pred_plus = residual_func(theta_plus, g, p, target)
                grad[i] += (pred_plus - pred) / h * pred
        for i in range(len(theta)):
            theta[i] -= lr * grad[i]
    return tuple(theta)

def predict_size_and_quality(g, p, theta_s, theta_q):
    """
    Predicts size and quality for a given configuration.
    
    Args:
        g: Geometry knob (voxels per axis).
        p: Texture knob (texture size per face).
        theta_s: Coefficients (m, a, b) for size.
        theta_q: Coefficients (k, a_prime, b_prime) for quality.
        
    Returns:
        S: Predicted size.
        Q: Predicted quality (SSIM).
    """
    m, a, b = theta_s
    k, a_prime, b_prime = theta_q
    
    S = (m / 3.0) * (g + a)**3 * (p + b)**2
    Q = k * (g + a_prime)**3 * (p + b_prime)**2
    
    return S, Q

def generate_sample_points(g_min, g_max, p_min, p_max, num_g_samples=5):
    """
    Generates sample points using the variable step-size strategy.
    
    Args:
        g_min: Minimum geometry knob value.
        g_max: Maximum geometry knob value.
        p_min: Minimum texture knob value.
        p_max: Maximum texture knob value.
        num_g_samples: Number of g values to sample.
        
    Returns:
        points: List of (g, p) tuples.
    """
    points = []
    # Start with an initial g value within the valid range [G]
    current_g = g_min
    for i in range(num_g_samples):
        if current_g > g_max:
            break
            
        # For each g, select max, min, and midpoint p values
        p_mid = (p_min + p_max) / 2.0
        p_values = [p_min, p_mid, p_max]
        
        for p in p_values:
            p_clamped = max(p_min, min(p_max, p))
            points.append((current_g, p_clamped))
            
        # Step size is 2 * previous g value
        current_g += 2 * current_g
        
    return points
```

**Edge Cases and Pitfalls:**
*   **MLP Exclusion:** The model excludes the MLP configuration because its size is small (KBs) and quantization is incompatible with commercial engines [S1]. If the MLP size becomes significant for a specific variant, this model will underestimate total size [G].
*   **SSIM Limitations:** The quality metric is SSIM, which aligns with human perception but may differ from PSNR [S1]. If PSNR is required, the model must be re-fitted with PSNR targets [G].
*   **Extrapolation:** The polynomial model is fitted within the sampled range. Extrapolating outside the range of $g$ and $p$ used for fitting may lead to inaccurate predictions [G].

## Operating characteristics
*   **Time Complexity:** The prediction itself is $O(1)$ given the coefficients, as it involves simple arithmetic operations [S1]. The cost lies in the initial curve fitting, which requires sampling a small number of configurations (e.g., 45 pairs in validation) [S1].
*   **Memory Complexity:** The model stores a small number of coefficients (3 for size, 3 for quality, total 6) [S1]. Memory usage is negligible compared to the NeRF model itself [S1].
*   **Measured Performance:** Validated on four objects with 45 configuration pairs [S1].
    *   Average error in quality prediction (SSIM): 0.0065, standard deviation 0.0088 [S1].
    *   Average error in size prediction: 3.3410, standard deviation 2.7345 [S1].
*   **Strengths:** Avoids the hours-long training time required for full NeRF optimization (e.g., on RTX 3090 GPUs) [S1]. Provides a white-box, interpretable model [S1].
*   **Limitations:** Limited to mesh-assisted NeRFs. Accuracy depends on the quality of the curve fitting and the representativeness of the sample points [S1]. Does not account for MLP configuration changes [S1].

## Background
*   **Origin:** Proposed in the NeRFlex paper [S1].
*   **Context:** Mobile-NeRF [6] and NeRF2Mesh [7] are examples of mesh-assisted real-time NeRF solutions that convert objects to voxel grid representations [S1]. The baking of data for these representations can take several hours on high-end GPUs [S1].
*   **Development:** The profiling module was designed to predict representation data size and rendering quality without training the network, addressing the high cost of configuration search [S1]. It uses SSIM for quality and total data size for memory load [S1].
*   **Usage:** Used in the NeRFlex framework for resource-aware real-time high-quality rendering on mobile devices [S1].

## Sources
[S1] NeRFlex: Resource-aware Real-time High-quality Rendering of Complex Scenes on Mobile Devices, https://doi.org/10.1109/icdcs63083.2025.00067, fetched 2026-10-29
