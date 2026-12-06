# Atmospheric Lighting Model

Also called: Atmospheric lighting for multi-field gradients, Multi-field Gradient Lighting, Multi-gradient Lighting

## Overview
The Atmospheric Lighting Model is a volume shading technique designed for multi-field data visualization that avoids the ambiguity and instability of surface normals derived from multi-variate gradients [S1][S2, unofficial][S3]. Unlike traditional lighting models that approximate a surface normal via the eigenvector of the largest eigenvalue of a metric tensor, this method attenuates light through the volume and modulates the voxel's initial color by the summed attenuation [S1][S2, unofficial][S3]. It provides simple, robust lighting cues for shape and curvature without relying on directional surface approximations that may flip or be undefined when eigenvalues are similar [S1][S2, unofficial][S3].

## How it works
The method operates during the volume rendering compositing pass [S1]. It replaces the standard normal-based illumination calculation with a density-dependent attenuation factor [S1].

### Inputs and Outputs
*   **Input:** A volume dataset where each sample contains $m$ scalar fields (e.g., temperature, humidity, pressure) [S1]. For each sample point $\mathbf{x}$ along a ray, the method requires the multi-field gradient information and the initial color $C_{\text{init}}$ assigned by the transfer function [S1].
*   **Output:** The final composited color $C_{\text{final}}$ for the pixel [S1].

### Data Structures
The core data structure is the **Metric Tensor** $[g_{ij}]$, a symmetric matrix describing the rate of change of the multi-field data in all directions at a sample point [S1].
*   **Fields:** The tensor is $m \times m$ for $m$ fields.
*   **Computation:** The elements $g_{ij}$ are derived from the partial derivatives of the fields. The differential change $d\Phi$ is calculated as:
    $$ d\Phi = \sum_{i=1}^{m} w_i \frac{\partial \Phi}{\partial u_i} du_i $$
    where $W$ is a diagonal weight matrix with weights $w_1, w_2, \dots, w_m$ [S1]. The metric tensor $[g_{ij}]$ is constructed from these derivatives to capture multi-variate structure [S1].

### Steps
1.  **Compute Multi-Gradient Magnitude:** For each sample along the ray, compute the metric tensor $[g_{ij}]$ [S1]. Extract a scalar magnitude representing the total change at that location. The sources specify three equivalent metrics for this magnitude:
    *   The L2 norm of the matrix $[g_{ij}]$ [S1].
    *   The magnitude of the largest eigenvalue of $[g_{ij}]$ [S1].
    *   The trace of $[g_{ij}]$ (sum of eigenvalues) [S1].
    This scalar value is used as an additional axis in the transfer function to determine opacity and initial color [S1].
2.  **Handle High-Dimensional Fields:** If the number of fields $m$ is three or more, apply the gradient portion of the transfer function separably to accommodate hardware limitations [S1].
3.  **Atmospheric Attenuation:** During compositing, accumulate the attenuation through the volume [S1]. The light is attenuated based on the density/gradient magnitude of the samples traversed [S1][S2, unofficial].
4.  **Color Modulation:** Modulate the voxel's initial color $C_{\text{init}}$ (determined by the transfer function) by the summed attenuation factor [S1]. The attenuated color is then composited to form the final volume rendering [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atmospheric_lighting_model(ray_origin, ray_direction, step_size, volume_bounds, transfer_function):
    """
    ray_origin: (x, y, z) start of ray
    ray_direction: (dx, dy, dz) normalized direction
    step_size: float, distance between samples
    volume_bounds: object with .contains(pos) and .max_dist
    transfer_function: callable(fields, magnitude) -> (color, opacity)
    """
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_transmittance = 1.0
    accumulated_attenuation_sum = 0.0
    
    t = 0.0
    while t < volume_bounds.max_dist:
        pos = (ray_origin[0] + ray_direction[0]*t,
               ray_origin[1] + ray_direction[1]*t,
               ray_origin[2] + ray_direction[2]*t)
        
        if not volume_bounds.contains(pos):
            break
            
        # Retrieve multi-field data and gradients at pos
        fields = volume.sample_fields(pos)
        grads = volume.sample_gradients(pos)
        
        # Compute metric tensor [g_ij] from gradients
        m = len(fields)
        g = [[0.0]*m for _ in range(m)]
        for i in range(m):
            for j in range(m):
                val = 0.0
                for k in range(m):
                    val += grads[k][i] * grads[k][j]
                g[i][j] = val
                
        # Extract scalar magnitude (L2 norm of tensor)
        magnitude = 0.0
        for i in range(m):
            for j in range(m):
                magnitude += g[i][j]**2
        magnitude = magnitude**0.5
        
        # Apply transfer function (separable if m >= 3) [S1]
        color, opacity = transfer_function(fields, magnitude)
        
        # Compute local attenuation for this segment [G]
        # Attenuation factor T_seg = exp(-sigma_t * delta_s)
        # sigma_t is derived from the gradient magnitude as a proxy for density [G]
        sigma_t = magnitude * 0.1  # Scaling factor to prevent over-attenuation [G]
        t_seg = math.exp(-sigma_t * step_size)
        
        # Update accumulated attenuation sum for color modulation [S1]
        accumulated_attenuation_sum += sigma_t * step_size
        modulation_factor = math.exp(-accumulated_attenuation_sum)
        
        # Modulate initial color by summed attenuation [S1]
        modulated_color = (color[0]*modulation_factor,
                           color[1]*modulation_factor,
                           color[2]*modulation_factor)
        
        # Standard front-to-back compositing
        alpha = opacity
        if alpha > 0.001:
            accumulated_color = (
                accumulated_color[0]*(1-alpha) + modulated_color[0]*alpha,
                accumulated_color[1]*(1-alpha) + modulated_color[1]*alpha,
                accumulated_color[2]*(1-alpha) + modulated_color[2]*alpha
            )
            accumulated_transmittance *= (1 - alpha)
            
        t += step_size
        
    return accumulated_color
```

### Parameters
*   **Metric Tensor Norm:** The choice of L2 norm, largest eigenvalue, or trace [S1].
*   **Weights:** The diagonal weights $w_i$ in the weight matrix $W$ [S1].
*   **Separable Application:** For $m \ge 3$, the gradient transfer function is applied separably [S1].

### Edge Cases and Pitfalls
*   **Gradient Flip:** Using the eigenvector of the largest eigenvalue as a normal is problematic because the gradient can flip direction in local neighborhoods [S1][S2, unofficial][S3]. The Atmospheric Lighting Model avoids this by not using a normal [S1][S2, unofficial][S3].
*   **Ambiguous Eigenvalues:** The choice of eigenvector is unclear when two or more eigenvalues have the same or similar values [S1][S2, unofficial][S3]. The Atmospheric Lighting Model avoids this ambiguity [S1][S2, unofficial][S3].
*   **Orientation Mismatch:** The orientation of the multi-field gradient may not correspond to the surface of the classified region [S1][S2, unofficial][S3]. The Atmospheric Lighting Model does not rely on surface orientation [S1][S2, unofficial][S3].

## Operating characteristics
*   **Strengths:** Robustness in multi-field data visualization; avoids normal estimation artifacts (flipping, ambiguity); simple to implement; provides shape and curvature cues via attenuation [S1][S2, unofficial][S3].
*   **Limitations:** Does not provide explicit surface normal-based shading (e.g., specular highlights); relies on attenuation which may be less intuitive for some features than normal-based lighting; requires computation of multi-field gradients and metric tensors [S1].

## Background
The Atmospheric Lighting Model was introduced by Kniss, Hansen, Grenier, and Robinson in the context of visualizing multivariate meteorological simulations [S1]. It was developed to address the limitations of traditional lighting models when applied to multi-field data, where surface normals derived from gradients are unstable or misleading [S1][S2, unofficial][S3]. The method was demonstrated on datasets involving temperature, humidity, and pressure fields [S1][S2, unofficial].

## Sources
[S1] Volume Rendering Multivariate Data to Visualize Meteorological Simulations: A Case Study, https://doi.org/10.2312/vissym/vissym02/189-194, fetched 2026-10-26
[S2] Volume rendering multivariate data to visualize meteorological ..., https://www.researchgate.net/publication/262237652_Volume_rendering_multivariate_data_to_visualize_meteorological_simulations_a_case_study, fetched 2026-10-29 (unofficial)
[S3] Volume Rendering Multivariate Data to Visualize ..., https://publications.sci.utah.edu/publications/jmk02/jmk_vissym02.pdf, fetched 2026-10-28
