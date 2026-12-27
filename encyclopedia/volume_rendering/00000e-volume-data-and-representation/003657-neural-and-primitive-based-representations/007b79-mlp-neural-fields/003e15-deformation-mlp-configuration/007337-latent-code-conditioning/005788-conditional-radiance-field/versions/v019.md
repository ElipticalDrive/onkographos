# Conditional Radiance Field

Also called: Auto-decoder NeRF, Prior Learning, category-level NeRF

## Overview
The Conditional Radiance Field extends the standard Neural Radiance Field (NeRF) representation to model an entire object class (e.g., chairs) rather than a single static scene, enabling editing and interpolation of shape and appearance [S1, S2]. It achieves this by conditioning a shared neural field decoder on instance-specific latent vectors for shape and color, allowing the network to represent diverse instances within a class through a unified parameterization [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A 3D spatial location $x = (x, y, z)$, a viewing direction $d = (\phi, \theta)$, a latent shape code $z^{(s)}$, and a latent color code $z^{(c)}$ [S1].
*   **Outputs:** A scalar density $\sigma$ and a radiance (color) vector $c = (r, g, b)$ [S1].

**Data Structures:**
*   **Latent Codes:** Two distinct vectors per instance: $z^{(s)} \in \mathbb{R}^{D_s}$ for shape and $z^{(c)} \in \mathbb{R}^{D_c}$ for color/appearance [S1].
*   **Network $F$:** A Multi-Layer Perceptron (MLP) parametrized by weights $\Theta$ [S1].

**Algorithm:**
1.  **Ray Sampling:** For a given camera ray $r$ originating from a pixel, sample $N_c$ 3D points $\{t_i\}_{i=1}^{N_c}$ along the ray, ordered from near to far [S1].
2.  **Latent Code Acquisition:** Generate the conditioning latent code $z = E(I)$ using an encoder or embedding mechanism $E$, typically implemented as a neural network [S2].
3.  **Neural Field Evaluation:** For each sampled point $t_i$, compute the density $\sigma_i$ and radiance $c_i$ using the conditional neural field $F_\Theta$:
    $$ (\sigma_i, c_i) = F_\Theta(t_i, d, z^{(s)}, z^{(c)}) $$
    The network architecture ensures that $\sigma_i$ is independent of the viewing direction $d$, while $c_i$ depends on both position $t_i$ and direction $d$ [S1].
4.  **Alpha Compositing:** Compute the alpha value $\alpha_i$ for each sample based on the density $\sigma_i$ and the distance $\delta_i$ to the next sample:
    $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
    where $\delta_i = t_{i+1} - t_i$ is the distance between adjacent samples [S1].
5.  **Pixel Color Rendering:** Compute the final pixel color $\hat{C}$ using the weighted sum over all samples:
    $$ \hat{C}(r, z^{(s)}, z^{(c)}) = \sum_{i=1}^{N_c} c_i \alpha_i \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    [S1]

**Pseudocode:**
```python
import math

def conditional_radiance_field_rendering(ray_origin, ray_direction, t_near, t_far, 
                                       shape_code, color_code, network_F, num_samples):
    """
    Renders a single pixel using a Conditional Radiance Field.
    
    Args:
        ray_origin: 3D vector, origin of the camera ray.
        ray_direction: 3D vector, direction of the camera ray.
        t_near: Float, near clipping plane distance along the ray.
        t_far: Float, far clipping plane distance along the ray.
        shape_code: Latent vector z^(s) for shape conditioning.
        color_code: Latent vector z^(c) for appearance conditioning.
        network_F: The MLP decoder function F_theta.
        num_samples: Integer N_c, number of points to sample along the ray.
        
    Returns:
        pixel_color: 3D vector (r, g, b).
    """
    # 1. Sample points along the ray uniformly from near to far
    depths = [t_near + i * (t_far - t_near) / (num_samples - 1) for i in range(num_samples)]
    points = [(ray_origin[0] + ray_direction[0] * d, 
               ray_origin[1] + ray_direction[1] * d, 
               ray_origin[2] + ray_direction[2] * d) for d in depths]
    
    pixel_color = [0.0, 0.0, 0.0]
    accumulated_transmittance = 1.0
    
    for i in range(num_samples):
        point = points[i]
        # 2. Evaluate Neural Field
        density, radiance = network_F(point, ray_direction, shape_code, color_code)
        
        # 3. Compute delta and alpha
        if i < num_samples - 1:
            delta = depths[i+1] - depths[i]
        else:
            delta = 1.0  # [G] Fallback for last sample; source [S1] implies delta_i = t_{i+1} - t_i
            
        alpha = 1.0 - math.exp(-density * delta)
        
        # 4. Composite
        contribution = [radiance[k] * alpha * accumulated_transmittance for k in range(3)]
        pixel_color = [pixel_color[k] + contribution[k] for k in range(3)]
        
        # Update transmittance for next sample
        accumulated_transmittance *= (1.0 - alpha)
        
        # Early termination optimization [G]
        if accumulated_transmittance < 1e-5:
            break
            
    return pixel_color
```

**Parameters:**
*   $N_c$: Number of samples per ray. Not given in the sources [S1].
*   $z^{(s)}, z^{(c)}$: Latent vectors. Dimensions $D_s, D_c$ are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Density Independence:** The density output $\sigma$ must be explicitly decoupled from the viewing direction $d$ in the network architecture to satisfy the physical model described in [S1].
*   **Precision:** Exponential operations in alpha compositing can suffer from underflow for very small $\sigma \delta$ or overflow for large values; standard clamping or log-space accumulation is recommended [G].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of samples $N_c$ and the cost of evaluating the MLP $F$ per sample [G].
*   **Memory Complexity:** Requires storing the network parameters $\Theta$ and the latent codes $z^{(s)}, z^{(c)}$ for all instances in the class [G]. The size of the latent codes is not given in the sources [S1].
*   **Strengths:** Enables independent editing of shape and appearance; allows interpolation between instances; provides a compact representation for a class of objects compared to storing individual NeRFs [S1, S2].
*   **Limitations:** Requires training on a dataset of multiple instances; performance depends on the quality and smoothness of the latent space [S1, S2].
*   **When to use:** When the goal is to model a category of objects (e.g., chairs, cars) and enable editing or generation of novel instances within that category [S1].
*   **When not to use:** For single, static scenes where no editing or generalization across instances is required; standard NeRF is more appropriate [G].

## Background
The Conditional Radiance Field was introduced in "Editing Conditional Radiance Fields" (ICCV 2021) [S1]. It builds on [Latent Code Conditioning](16345-latent-code-conditioning.md) to enable editing over an entire shape class [S1]. The concept of using latent variables to alter radiance field characteristics is also discussed in broader reviews of semantically-aware NeRFs [S2].

## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
