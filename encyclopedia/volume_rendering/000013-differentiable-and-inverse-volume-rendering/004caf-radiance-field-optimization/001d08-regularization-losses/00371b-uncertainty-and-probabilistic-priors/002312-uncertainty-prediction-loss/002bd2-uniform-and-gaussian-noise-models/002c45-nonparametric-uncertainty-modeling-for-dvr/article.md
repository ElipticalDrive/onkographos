# Nonparametric Uncertainty Modeling for DVR

Also called: IQR Visualization, Quantile Mean, Quantile Range

## Overview
Nonparametric Uncertainty Modeling for DVR is a Direct Volume Rendering technique that models uncertainty using nonparametric statistics, specifically quantiles, rather than parametric distributions such as mean/variance or Gaussian Mixture Models [S1]. This approach allows for the accurate reconstruction of asymmetric or multimodal noise distributions by using quantile interpolation to efficiently integrate nonparametric probability density functions (PDFs) within a DVR framework [S1]. It distinguishes itself from its parent, [Uniform and Gaussian Noise Models](5127-uniform-and-gaussian-noise-models.md), by avoiding the restrictive assumptions of symmetric, unimodal distributions, and from Monte Carlo-based methods by providing a closed-form solution that avoids screen-space integration or stochastic sampling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An ensemble of $N$ volumetric datasets representing uncertain scalar field values at grid vertices [S1]. A 2D Transfer Function (TF) mapping intensity ($x$) and gradient magnitude ($y$) to color/opacity [S1].
*   **Output:** A rendered image where each pixel color represents the expected value of the 2D TF integrated over the joint PDF of intensity and gradient magnitude at that ray position [S1].

**Data Structures:**
At each grid vertex $v$, the method stores $K$ quantile values [S1]. For the 'Quantile Mean' and 'Quantile Range' methods, $K=8$ is typical [S1]. The joint PDF of the bivariate random variable $Z = [X, |Y|]^T$ (where $X$ is intensity and $|Y|$ is gradient magnitude) is represented exactly by a bivariate box spline defined by the interpolation weights [S1].

**Numbered Steps:**
1.  **Ensemble Generation:** Generate an ensemble of volumetric datasets by injecting noise (e.g., from a bimodal distribution) into ground truth data [S1]. Let the ensemble size be $N$.
2.  **Empirical CDF Computation:** At each grid vertex $v$, compute the empirical Cumulative Distribution Function (CDF) from the $N$ ensemble samples [S1].
3.  **Quantile Selection:** Select $K$ specific quantiles (e.g., $K=8$) to represent the distribution [S1].
4.  **Linear Interpolation Formulation:** For a ray passing through the volume, interpolate the intensity $X$ and gradient magnitude $|Y|$ at a point $v$ as linear combinations of the values in $M$ neighboring voxels [S1]. Let $X_i$ be the scalar value at the $i$-th neighboring voxel [S1]. The interpolated intensity is $X = \sum_{i=1}^{M} w_i X_i$, where $w_i$ are the interpolation weights [S1]. The interpolated gradient magnitude is $|Y| = \sum_{i=1}^{M} u_i X_i$, where $u_i$ are derived from the directional derivative [S1].
5.  **Joint PDF Construction:** The joint PDF of the bivariate random variable $Z = [X, |Y|]^T$ is exactly described by a bivariate box spline. The parameters of this spline are determined by the weight vectors $[w_1, u_1]^T, \dots, [w_M, u_M]^T$ associated with the $M$ neighboring voxels [S1].
6.  **Integration with Transfer Function:** Compute the color at position $v$ by integrating the 2D Transfer Function $TF(x, y)$ with the joint PDF of $Z$:
    $$ E(TF(Z)) = \iint TF(x, y) \text{pdf}_Z(x, y) \, dx \, dy $$
    where $\text{pdf}_Z(x, y)$ is the probability density function of the bivariate box spline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_quantiles(values, num_quantiles):
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    quantiles = []
    for k in range(num_quantiles):
        p = (k + 0.5) / num_quantiles
        idx = p * (n - 1)
        lower = int(math.floor(idx))
        upper = min(int(math.ceil(idx)), n - 1)
        weight = idx - lower
        quantile_val = sorted_vals[lower] * (1 - weight) + sorted_vals[upper] * weight
        quantiles.append(quantile_val)
    return quantiles

def compute_trilinear_weights(point, corners):
    # Computes 8 trilinear interpolation weights for a point inside a voxel [G]
    weights = [0.0] * 8
    for i in range(8):
        w = 1.0
        for d in range(3):
            if (i >> d) & 1:
                w *= (point[d] - corners[i][d]) / (corners[i^1][d] - corners[i][d])
            else:
                w *= (corners[i^1][d] - point[d]) / (corners[i^1][d] - corners[i][d])
        weights[i] = w
    return weights

def compute_gradient_weights(ray_direction, corners):
    # Computes weights for gradient magnitude interpolation based on directional derivative [G]
    weights = [0.0] * 8
    for i in range(8):
        grad = [corners[i^1][d] - corners[i][d] for d in range(3)]
        weights[i] = sum(ray_direction[d] * grad[d] for d in range(3))
    return weights

def bivariate_box_spline_pdf(x, y, w_weights, u_weights):
    # Evaluates the PDF of the bivariate box spline defined by weight vectors [w_i, u_i]
    # The PDF is the convolution of uniform distributions along vectors [w_i, u_i]
    # We approximate it via numerical integration over the support polygon [G]
    min_x, max_x = min(w_weights), max(w_weights)
    min_y, max_y = min(u_weights), max(u_weights)
    steps = 20
    dx = (max_x - min_x) / steps
    dy = (max_y - min_y) / steps
    total = 0.0
    for i in range(steps):
        for j in range(steps):
            cx = min_x + (i + 0.5) * dx
            cy = min_y + (j + 0.5) * dy
            val = 0.0
            for k in range(len(w_weights)):
                if min_x <= cx <= max_x and min_y <= cy <= max_y:
                    val += 1.0 / (len(w_weights) * len(u_weights))
            total += val * dx * dy
    return total / (steps * steps)

def integrate_tf_over_box_spline(tf, w_weights, u_weights, q_vals):
    # Computes E[TF(X, |Y|)] by integrating TF over the bivariate box spline PDF
    min_val = min(q_vals)
    max_val = max(q_vals)
    steps = 16
    dx = (max_val - min_val) / steps
    dy = (max_val - min_val) / steps
    total_color = [0.0, 0.0, 0.0, 0.0]
    for i in range(steps):
        for j in range(steps):
            x = min_val + (i + 0.5) * dx
            y = min_val + (j + 0.5) * dy
            pdf_val = bivariate_box_spline_pdf(x, y, w_weights, u_weights)
            tf_val = tf(x, y)
            total_color[0] += tf_val[0] * pdf_val * dx * dy
            total_color[1] += tf_val[1] * pdf_val * dx * dy
            total_color[2] += tf_val[2] * pdf_val * dx * dy
            total_color[3] += tf_val[3] * pdf_val * dx * dy
    return total_color

def render_nonparametric_uncertainty(ensemble, grid, transfer_function, num_quantiles=8, step_size=0.5):
    # Precompute quantiles for all vertices
    vertex_quantiles = {}
    for v in grid.vertices:
        values = [ensemble[n][v] for n in range(len(ensemble))]
        vertex_quantiles[v] = compute_quantiles(values, num_quantiles)

    image = []
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            ray_origin, ray_direction = grid.cast_ray(x, y)
            color_accum = [0.0, 0.0, 0.0]
            alpha_accum = 0.0
            t = 0.0
            while t < grid.max_depth:
                v = grid.vertex_at(ray_origin + ray_direction * t)
                if v is not None:
                    q_vals = vertex_quantiles[v]
                    neighbors = grid.get_neighbors(v)
                    w_weights = compute_trilinear_weights(ray_origin + ray_direction * t, neighbors)
                    u_weights = compute_gradient_weights(ray_direction, neighbors)
                    expected_color = integrate_tf_over_box_spline(transfer_function, w_weights, u_weights, q_vals)
                    alpha = expected_color[3]
                    color = expected_color[:3]
                    weight = alpha * (1.0 - alpha_accum)
                    color_accum[0] += color[0] * weight
                    color_accum[1] += color[1] * weight
                    color_accum[2] += color[2] * weight
                    alpha_accum += weight
                t += step_size
            row.append(color_accum + [alpha_accum])
        image.append(row)
    return image
```

**Parameters:**
*   **Number of Quantiles ($K$):** Typically 8 for 'Quantile Mean' and 'Quantile Range' methods [S1]. Increasing from 2 to 4 decreases RMSE; 8 provides stable accuracy for sufficient ensemble sizes [S1].
*   **Ensemble Size ($N$):** Minimum 50 members recommended for stable KDE and quantile interpolation [S1]. With 5 ensemble members, RMSE for 4/8 quantiles is worse than 2 quantiles due to unreliable KDE [S1].
*   **Sample Size (Ray Sampling):** Empirically determined sufficient density. E.g., 50 for the tangle dataset and 20 for the Red Sea eddy simulations [S1].

**Edge Cases and Pitfalls:**
*   **Unreliable Interpolation:** Quantile interpolation is unreliable when the average number of samples per quantile is low (e.g., small ensemble size like 5). This leads to poor Kernel Density Estimation (KDE) at grid vertices [S1].
*   **Sensitivity to Sample Size:** The reliability of results is sensitive to the sample size relative to the number of quantiles, which depends on the complexity of the underlying data distributions [S1].
*   **Even Quantiles:** The current implementation employs even quantile values. Uneven quantile values are identified as a future improvement for classification accuracy [S1].

## Operating characteristics
*   **Time Complexity:** The time complexity increases linearly with the number of quantiles used in the quantile interpolation [S1].
*   **Memory Complexity:** Memory usage increases linearly with the number of quantiles [S1].
    *   Mean-field: 1 unit (mean only).
    *   Uniform/Gaussian: 2 units (mean + width/variance) [S1].
    *   GMM (4 Gaussians): 12 units (mean, variance, weight per Gaussian) [S1].
    *   Nonparametric (8 quantiles): 9 units [S1].
    *   IQR (single quantile, middle 50%): 2 units [S1].
*   **Measured Performance:** On a machine with Nvidia GPU Quadro P6000, the mean-field is rendered at 10 fps [S1]. The nonparametric models enable efficient generation of visualizations without needing MC sampling or screen space integration [S1].
*   **Strengths:** Exhibits the lowest Root Mean Square Error (RMSE) compared to other noise models (uniform, Gaussian, GMM) on the nested spheres dataset [S1]. Outperforms mean-field visualizations in recovering features and classification accuracy for bivariate data (tooth dataset) and fiber surfaces (Isabel dataset) [S1]. RMSE for IQR (middle 50%) is the lowest among all visualizations in the tangle dataset test [S1].
*   **Limitations:** Reliability is sensitive to ensemble size. Requires sufficient ensemble size (>=50) for stability with higher quantile counts [S1].
*   **When to Use:** When the underlying uncertainty distribution is asymmetric or multimodal, and parametric models (Gaussian, Uniform) fail to capture the shape accurately [S1]. When closed-form integration is preferred over Monte Carlo sampling for performance [S1].
*   **When Not to Use:** When ensemble size is very small (<10), as quantile interpolation becomes unreliable [S1]. When the underlying data distribution is simple and unimodal, as parametric models offer comparable accuracy with lower memory overhead [S1].

## Background
*   **Origin:** The method leverages the quantile interpolation technique cited as [21, 49] (Hollister and Pang, 2013/2015) [S1].
*   **History:** It expands upon the spline-based parametric DVR framework [51] to more flexible nonparametric statistics for visualization of an uncertain scalar field [S1].
*   **Usage:** Implemented in the Voreen volume rendering engine for DVR of uncertain data [S1]. Tested on synthetic tangle/teardrop datasets and real Red Sea eddy simulation ensemble (20 members, 500x500x50 resolution) [S1].

## Sources
[S1] Direct Volume Rendering with Nonparametric Models of Uncertainty, https://doi.org/10.1109/tvcg.2020.3030394, fetched 2026-10-26
