# ST-NeRF

Also called: Spatially and temporally consistent NeRF

## Overview
ST-NeRF is a layered neural radiance field representation designed for editable free-viewpoint videos of dynamic scenes containing independently moving or articulated objects [S1, unofficial]. It solves the problem of spatial and temporal consistency in dynamic radiance fields by disentangling the positions, deformations, and appearance of distinct scene entities into separate layers [S1, unofficial]. Unlike monolithic dynamic NeRFs that model the entire scene as a single continuous function, ST-NeRF assigns a separate continuous function spanning space and time to each dynamic entity, enabling precise spatial editing (e.g., affine transformation, insertion, removal) and temporal editing (e.g., re-timing) [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ synchronized videos captured from cameras at regular intervals (typically 16 cameras in a half-circle configuration) [S1, unofficial]. Additionally, human-background segmentation masks are provided as input [S1, unofficial].
*   **Outputs:** A layered representation where each layer corresponds to a dynamic entity (e.g., a performer) [S2]. Rendering produces accumulated densities and colors for novel viewpoints by casting rays through these layers [S1, unofficial].

**Data Structures:**
The scene is represented as a collection of layers [S1, unofficial]. Each layer $L_i$ corresponds to a specific dynamic entity [S2]. The core data structure is a Multi-Layer Perceptron (MLP) $F_\Theta$ for each entity, which takes spatial coordinates, viewing direction, and temporal information as input [S2].

**Method Steps:**
1.  **Layer Decomposition:** Identify bounding boxes for all independently moving and articulated objects in the scene [S1, unofficial]. Each object forms a separate layer [S1, unofficial].
2.  **Space-Time Deformation:** For a query point $\mathbf{x}$ at time $t$, a space-time deformation module predicts a canonical coordinate $\mathbf{x}'$ [S1, unofficial]. This module maps the dynamic, time-varying position of the entity to a canonical space, ensuring spatial and temporal coherence [S1, unofficial]. The frame number (or timestamp) is directly encoded into the model to facilitate this disentanglement [S2].
3.  **Neural Radiance Field Evaluation:** The canonical coordinate $\mathbf{x}'$ and the viewing direction $\mathbf{d}$ are passed to a neural radiance module (MLP) [S2]. This module predicts the volume density $\sigma$ and view-dependent color $\mathbf{c}$ in the canonical space [S1, unofficial].
4.  **Rendering:** To render a novel view, rays are cast through the scene [S1, unofficial]. For each ray, the algorithm iterates through the layers [S1, unofficial]. It samples points along the ray, applies the space-time deformation for the current time step, and evaluates the corresponding MLP to obtain $\sigma$ and $\mathbf{c}$ [S1, unofficial]. Standard volume rendering integration is used to accumulate the final color and opacity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_st_nerf(ray_origin, ray_direction, time_step, layers, t_near, t_far, num_samples):
    """
    Renders a single ray through the layered ST-NeRF representation.
    
    Args:
        ray_origin: list of 3 floats, origin of the ray.
        ray_direction: list of 3 floats, normalized direction of the ray.
        time_step: float, the timestamp/frame number for the current view.
        layers: list of dicts, each containing 'deformation_mlp' and 'radiance_mlp' callables.
        t_near: float, near clipping plane distance.
        t_far: float, far clipping plane distance.
        num_samples: int, number of points sampled along the ray.
        
    Returns:
        color: list of 3 floats, accumulated color.
        depth: float, accumulated depth.
    """
    dt = (t_far - t_near) / num_samples
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_depth = 0.0
    transmittance = 1.0
    
    # Layers must be sorted by depth along the ray for correct compositing.
    # Sorting logic omitted as it depends on layer bounding boxes [G].
    for layer in layers:
        layer_color = [0.0, 0.0, 0.0]
        layer_depth = 0.0
        layer_transmittance = 1.0
        
        for i in range(num_samples):
            t = t_near + (i + 0.5) * dt
            point = [ray_origin[j] + ray_direction[j] * t for j in range(3)]
            
            canonical_point = layer['deformation_mlp'](point, time_step)
            sigma, color = layer['radiance_mlp'](canonical_point, ray_direction)
            
            alpha = 1.0 - math.exp(-sigma * dt)
            weight = layer_transmittance * alpha
            layer_color = [layer_color[j] + weight * color[j] for j in range(3)]
            layer_depth += weight * t
            layer_transmittance *= (1.0 - alpha)
            
            if layer_transmittance < 1e-4:
                break
                
        # Composite layer contribution into the final image
        weight = transmittance * (1.0 - layer_transmittance)
        accumulated_color = [accumulated_color[j] + weight * layer_color[j] for j in range(3)]
        accumulated_depth += weight * layer_depth
        transmittance *= layer_transmittance
        
        if transmittance < 1e-4:
            break
            
    return accumulated_color, accumulated_depth
```

**Parameters:**
*   **Number of Cameras:** 16 synchronized cameras [S1, unofficial].
*   **Camera Arrangement:** Regular intervals in a half-circle [S1, unofficial].
*   **Time Encoding:** Frame number is directly encoded into the model [S2].

**Edge Cases and Pitfalls:**
*   **Occlusion Handling:** Since layers are independent, occlusion between entities must be handled during the ray traversal [S1, unofficial]. The sources mention casting rays through multiple layers resulting in accumulated densities, implying a standard alpha-compositing order or depth-sorting is required, but the specific occlusion resolution strategy is not explicitly detailed [S1, unofficial].
*   **Background:** The background is treated as a separate layer or handled via segmentation masks [S1, unofficial]. The method relies on human-background segmentation masks as input [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Enables fine-grained neural scene editing, including rescaling, shifting, duplication, removal of performers, and temporal rearrangements (re-timing) [S1, unofficial]. Disentangles space and time, facilitating spatial editing techniques like affine transformation [S2].
*   **Limitations:** Requires a large number of input views (16 synchronized cameras) [S1, unofficial]. Relies on accurate segmentation masks for the layers [S1, unofficial]. Current implementation is limited to rigid or articulated objects defined by bounding boxes; non-rigid scene editing is noted as future work [S1, unofficial].

## Background
ST-NeRF was introduced by Zhang et al. [S1, unofficial]. It is part of the broader research into layered neural scene representations for editable free-viewpoint videos [S1, unofficial]. The method addresses the limitations of monolithic dynamic NeRFs by providing explicit control over individual scene entities [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
