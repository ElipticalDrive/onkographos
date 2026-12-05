# NeRF with Local Neural Fields (Nerflets)
Also called: Local Radiance Fields, Nerflets

## Overview
Nerflets represent a 3D scene as a structured, irregular set of local neural radiance fields, where each nerflet maintains its own spatial position, orientation, and extent to contribute to density, radiance, and semantic reconstructions within its region of influence [S1]. Unlike global implicit representations or methods requiring expensive 3D ground-truth supervision for decomposition, Nerflets optimize a joint set of local parameters using only 2D image and panoptic segmentation supervision, enabling efficient, scalable, and editable scene representation [S1].

## How it works
### Inputs and Outputs
**Inputs:** A set of posed RGB images and optionally 2D panoptic segmentation masks aligned with the images [S1].
**Outputs:** Synthesized novel view images, semantic maps, and instance labels [S1].

### Data Structures
Each nerflet $i$ stores the following fields [S1]:
1. **Pose Parameters (9 DOF):** A 3D center $\mu_i$, 3 per-axis radii, and 3 rotation angles that define the local coordinate frame and spatial extent [S1].
2. **Miniature MLP ($f_i$):** A small neural network that takes local coordinates as input and outputs density $\sigma$ and color $c$ [S1].
3. **Semantic Logit Vector ($s_i$):** A single vector storing semantic logits for scene categories [S1].
4. **Instance ID ($I_{nsi}$):** An integer label indicating which real-world object instance the nerflet belongs to [S1].

### Influence Function
The influence of every nerflet is modulated by a radial basis function (RBF) which falls off with increasing distance from the nerflet center according to its orientation and radii [S1]. The exact functional form of the RBF is not given in the sources [S1].

### Numbered Steps
1. **Ray Sampling:** Sample $K$ points $x_k$ along a ray defined by origin $o$ and direction $d$, as in standard NeRF [S1].
2. **Local Coordinate Transformation:** For each sample $x_k$ and nerflet $i$, transform the point into the local coordinate frame using the center, rotation angles, and radii [S1].
3. **Influence Weight Calculation:** Compute the influence weight $w_{k,i}$ for each nerflet at sample $x_k$ using the RBF based on the distance in the local frame [S1].
4. **Nerflet Query:** Query the miniature MLP $f_i$ with the local coordinates to obtain local density $\sigma_{k,i}$ and color $c_{k,i}$ [S1].
5. **Aggregation:** Average the results from the evaluated nerflet MLPs, weighting by the influence each nerflet has over that sample [S1].
6. **Volume Rendering:** Perform standard density-based volume rendering integration over the samples to compute the pixel color [S1].
7. **Semantic Aggregation:** Aggregate semantic logits across samples and nerflets; the exact formula is not given in the sources [S1].
8. **Training:** Optimize all continuous parameters (pose, MLP weights, semantic logits) jointly using a single training stage with 2D supervision [S1].
9. **Instance Assignment:** After training, assign instance labels based on the scene structure [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def nerflet_render(ray_origin, ray_direction, nerflets, num_samples, t_min, t_max):
    """
    Renders a single ray using the Nerflets representation.
    
    Args:
        ray_origin: (3,) array, camera origin.
        ray_direction: (3,) array, normalized ray direction.
        nerflets: List of Nerflet objects.
        num_samples: Integer, number of sample points along the ray.
        t_min, t_max: Floats, scene bounds along the ray.
        
    Returns:
        color: (3,) array, rendered RGB color.
        semantic_logits: (C,) array, aggregated semantic logits.
    """
    # 1. Sample points along the ray
    t_vals = np.linspace(t_min, t_max, num_samples)
    points = ray_origin + ray_direction * t_vals[:, np.newaxis]  # (K, 3)
    
    aggregated_color = np.zeros(3)
    aggregated_semantic = np.zeros(nerflets[0].semantic_logit.shape[0])
    transmittance = 1.0
    
    for k in range(num_samples):
        x_k = points[k]
        
        local_density_sum = 0.0
        local_color_sum = np.zeros(3)
        local_semantic_sum = np.zeros(nerflets[0].semantic_logit.shape[0])
        
        # 2-4. Iterate over nerflets, compute influence, query MLP
        for nerflet in nerflets:
            # Transform to local frame using center and rotation angles [S1]
            x_local = nerflet.transform_to_local(x_k)
            
            # Compute normalized distance using per-axis radii [S1]
            normalized_dist = np.linalg.norm(x_local / nerflet.radii)
            
            # Influence weight via RBF (exact form not given) [S1]
            weight = np.exp(-normalized_dist**2)
            
            # Query miniature MLP for density and color [S1]
            sigma_i, color_i = nerflet.mlp(x_local)
            
            # 5. Weighted aggregation
            local_density_sum += weight * sigma_i
            local_color_sum += weight * sigma_i * color_i
            local_semantic_sum += weight * sigma_i * nerflet.semantic_logit
            
        # Guard for zero density [G]
        if local_density_sum < 1e-6:
            continue
            
        sigma_k = local_density_sum
        color_k = local_color_sum / local_density_sum
        semantic_k = local_semantic_sum / local_density_sum
        
        # 6. Volume Rendering Step
        delta_t = t_vals[1] - t_vals[0]
        alpha_k = 1.0 - np.exp(-sigma_k * delta_t)
        
        contribution = transmittance * alpha_k
        aggregated_color += contribution * color_k
        aggregated_semantic += contribution * semantic_k
        transmittance *= (1.0 - alpha_k)
        
        # Early termination if transmittance is negligible [G]
        if transmittance < 1e-4:
            break
            
    return aggregated_color, aggregated_semantic

class Nerflet:
    def __init__(self, center, radii, rotation_angles, mlp, semantic_logit, instance_id):
        self.center = center          # (3,)
        self.radii = radii            # (3,)
        self.rotation_angles = rotation_angles  # (3,)
        self.mlp = mlp                # Miniature MLP function
        self.semantic_logit = semantic_logit    # (C,)
        self.instance_id = instance_id            # int
        
    def transform_to_local(self, x_world):
        """Transform world point to local coordinate frame [S1]."""
        # Standard rotation matrix construction from XYZ angles [G]
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(self.rotation_angles[0]), -np.sin(self.rotation_angles[0])],
                       [0, np.sin(self.rotation_angles[0]), np.cos(self.rotation_angles[0])]])
        Ry = np.array([[np.cos(self.rotation_angles[1]), 0, np.sin(self.rotation_angles[1])],
                       [0, 1, 0],
                       [-np.sin(self.rotation_angles[1]), 0, np.cos(self.rotation_angles[1])]])
        Rz = np.array([[np.cos(self.rotation_angles[2]), -np.sin(self.rotation_angles[2]), 0],
                       [np.sin(self.rotation_angles[2]), np.cos(self.rotation_angles[2]), 0],
                       [0, 0, 1]])
        R = Rz @ Ry @ Rx
        R_inv = R.T
        return R_inv @ (x_world - self.center)
```

### Parameters and Typical Values
*   **Pose Parameters:** 9 per nerflet (3 center, 3 radii, 3 rotation) [S1].
*   **Training:** Single stage, joint optimization [S1].
*   **Number of Nerflets ($N$):** Not given in the sources [S1].
*   **MLP Architecture:** "Miniature" or "tiny"; specific layer sizes are not given in the sources [S1].

### Edge Cases and Pitfalls
*   **Zero Density:** If the weighted density sum is zero, color aggregation is undefined; a guard condition should return a background color or transparent value [G].
*   **Degenerate Pose:** If radii are zero or rotation is singular, the local transformation may fail; initialization should ensure non-zero radii [G].
*   **Overlap:** Nerflets may overlap in space, which is handled by the RBF weighting mechanism [S1].

## Subtopics

### Incremental Implicit Scene Representation
Not given in the sources. [Link](21737-incremental-implicit-scene-representation.md)

## Operating characteristics
*   **Efficiency and Scalability:** The explicit structure encourages efficiency, compactness, and scalability for complex scenes [S1].
*   **Decomposition Quality:** Parsimony encourages the optimizer to decompose the scene into nerflets with consistent projections into novel panoptic images [S1].
*   **Semantic Benefit:** Semantic supervision can be beneficial for novel view synthesis [S1].
*   **Editability:** The explicit decomposition of the scene improves human interpretability and enables easy interactive editing, including adding and removing objects [S1].

## Background
Nerflets were introduced by Xiaoshuai Zhang, Abhijit Kundu, Thomas Funkhouser, Leonidas Guibas, Hao Su, and Kyle Genova in 2023 [S1]. The work addresses the limitations of existing semantics-aware NeRF methods, such as Panoptic Neural Fields (PNF) and DM-NeRF, which either require expensive 3D ground-truth supervision or lack explicit structure for direct editing [S1]. The method builds on the principles of hierarchical and local scene decomposition [Link](22843-hierarchical-and-local-scene-decomposition.md).

## Sources
[S1] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
