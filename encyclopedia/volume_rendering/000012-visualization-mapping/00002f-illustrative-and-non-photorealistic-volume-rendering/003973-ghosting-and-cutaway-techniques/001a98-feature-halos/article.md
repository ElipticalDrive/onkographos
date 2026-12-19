# Feature Halos

Also called: Auxiliary volume halos, Dark halo, Feature Halos Effect, Halo Effects, Haloing, Halos for Relative Depth, Null Halos, Silhouette Lines

## Overview
Feature halos are an illustrative volume rendering technique that enhances depth perception by darkening and increasing opacity in regions immediately surrounding foreground features, thereby obscuring background elements [S1, S3, unofficial][S5]. Unlike standard illumination which relies on shading, halos create a dark boundary that visually separates overlapping structures [S3, unofficial]. This method sets itself apart from siblings like [Strobe Silhouettes](17582-strobe-silhouettes.md) by modulating the volume's opacity and brightness in a view-dependent manner rather than adding discrete geometric primitives, and from [Cutaways](8474-cutaways.md) by preserving the volume structure while selectively hiding occluded content [S1, unofficial][S5].

## How it works
Halos are generated in planes orthogonal to the view vector to obscure background elements that would otherwise be visible in an accurate depiction [S3, unofficial][S5]. The method operates on a three-object logical model: **Selection** (the feature of interest), **Ghost** (the original position, often implicit), and **Background** (occluding environment) [S1, unofficial].

### Inputs and Outputs
*   **Input:** Volume data $V$, gradient field $\nabla V$, view direction $V_{dir}$, halo parameters ($k_{hpe}, k_{hse}$, brightness scalar $k_{b}$, opacity scalar $k_{o}$) [S5][S6, unofficial].
*   **Output:** Rendered image with darkened halo regions around features.

### Data Structures
*   **Volume Grid:** 3D array of scalar values [G].
*   **Gradient Field:** 3D array of 3D vectors, computed from $V$ [G].
*   **Halo Field:** 3D array of floats, storing the computed halo intensity $h(i)$ for each voxel [S5].

### Algorithm: Gradient-Based Halo Computation
This implementation follows the general method described in [S5][S6, unofficial], which computes halos based on local spatial properties and view alignment.

1.  **Compute Gradient:** Calculate the gradient magnitude $\|\nabla V(P)\|$ and direction for each voxel $P$ [G].
2.  **Initialize Halo Field:** Set $h(i) = 0$ for all voxels $i$ [G].
3.  **Compute Halo Influence:** For each voxel $i$ in the volume:
    a. Initialize $sum\_influence = 0$.
    b. For each neighbor $n$ in a defined neighborhood (e.g., 26-connected):
        i. Calculate distance $d = \|P_i - P_n\|$.
        ii. Calculate vector $D = P_i - P_n$.
        iii. Calculate normalized direction $D_{norm} = D / d$ [G].
        iv. Calculate view alignment factor: $A = (1 - \nabla V_n \cdot V_{dir})^{k_{hse}}$ [S6, unofficial].
        v. Calculate gradient orientation factor: $G = (\nabla V_n \cdot D_{norm})^{k_{hpe}}$ [S6, unofficial].
        vi. Calculate neighbor halo potential: $h_n = G \cdot A$ [S6, unofficial].
        vii. Add distance-weighted influence to sum: $sum\_influence += h_n / d^2$ [S5].
    c. Apply gradient complement to restrict halos to less interesting (low gradient) regions: $h(i) = sum\_influence \cdot (1 - \|\nabla V_i\|)$ [S5].
4.  **Apply Visual Appearance:**
    a. Calculate brightness reduction: $B_{halo} = k_b \cdot h(i)$ [S5].
    b. Calculate opacity increase: $O_{halo} = k_o \cdot h(i)$ [S5].
    c. During compositing, reduce the base brightness of voxel $i$ by $B_{halo}$ and increase its opacity contribution by $O_{halo}$ [S5][S6, unofficial].

### Formula
The halo effect size $h(i)$ at voxel $i$ is:

$$h(i) = \left( \sum_{n \in neighbors} \frac{h_n}{\|P_i - P_n\|^2} \right) (1 - \|\nabla V(P_i)\|)$$

Where the neighbor halo potential $h_n$ is:

$$h_n = \left( \nabla V(P_n) \cdot \frac{P_i - P_n}{\|P_i - P_n\|} \right)^{k_{hpe}} \left( 1 - \nabla V(P_n) \cdot V_{dir} \right)^{k_{hse}}$$

### Parameters
*   $k_{hpe}$: Controls how directly the neighbor's gradient must be oriented toward the current location. Typical value: 1.0 [S5][S6, unofficial].
*   $k_{hse}$: Controls how tightly halos are kept in the plane orthogonal to the view direction. Typical value: 2.0 [S5][S6, unofficial].
*   $k_b$: Scalar for brightness reduction.
*   $k_o$: Scalar for opacity increase.

### Edge Cases and Pitfalls
*   **Self-Obscuration:** Because halos are view-dependent, features do not cast halos on themselves, avoiding self-obscuration issues present in other methods like LIC [S5][S6, unofficial].
*   **Complexity Artifacts:** If features have high complexity, the haloing may look incorrect if depth sorting is not handled properly, as halos are often rendered as a separate pass or modulated opacity [S4].
*   **Accuracy vs. Perception:** An accurate depiction might show a background object in the place where the halo is applied, but the halo intentionally obscures it to reinforce depth cues [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_feature_halos(volume, view_direction, k_hpe=1.0, k_hse=2.0, k_b=0.5, k_o=0.5):
    """
    Compute feature halos for a volume dataset.
    
    Args:
        volume: 3D numpy array of scalar values.
        view_direction: 3D numpy array (unit vector) of the view direction.
        k_hpe: Gradient orientation exponent.
        k_hse: View alignment exponent.
        k_b: Brightness reduction scalar.
        k_o: Opacity increase scalar.
        
    Returns:
        brightness_mod: 3D array of brightness modifications.
        opacity_mod: 3D array of opacity modifications.
    """
    # Compute gradients using central differences for interior, forward/backward for boundaries
    grad_x = np.gradient(volume, axis=0)
    grad_y = np.gradient(volume, axis=1)
    grad_z = np.gradient(volume, axis=2)
    
    # Stack gradients into a 4D array (D, H, W, 3)
    gradients = np.stack((grad_x, grad_y, grad_z), axis=-1)
    
    # Compute gradient magnitudes
    grad_mags = np.sqrt(np.sum(gradients**2, axis=-1))
    
    # Initialize halo field
    halo_field = np.zeros_like(volume)
    
    # Get volume dimensions
    D, H, W = volume.shape
    
    # Precompute view direction dot products with gradients
    # grad_dot_view is (D, H, W)
    grad_dot_view = np.sum(gradients * view_direction, axis=-1)
    
    # View alignment factor: (1 - grad_dot_view)^k_hse
    # Clamp grad_dot_view to [-1, 1] to avoid numerical issues
    grad_dot_view_clamped = np.clip(grad_dot_view, -1.0, 1.0)
    view_align = np.power(1.0 - grad_dot_view_clamped, k_hse)
    
    # Compute halo influence
    # We iterate over each voxel and its neighbors
    for d in range(D):
        for h in range(H):
            for w in range(W):
                current_grad = gradients[d, h, w]
                current_grad_mag = grad_mags[d, h, w]
                
                sum_influence = 0.0
                
                # Iterate over 26 neighbors
                for dd in range(max(0, d-1), min(D, d+2)):
                    for hh in range(max(0, h-1), min(H, h+2)):
                        for ww in range(max(0, w-1), min(W, w+2)):
                            if dd == d and hh == h and ww == w:
                                continue
                                
                            neighbor_grad = gradients[dd, hh, ww]
                            
                            # Distance vector
                            dist_vec = np.array([d - dd, h - hh, w - ww])
                            dist = np.linalg.norm(dist_vec)
                            
                            if dist == 0:
                                continue
                                
                            dist_norm = dist_vec / dist
                            
                            # Gradient orientation factor: (grad_n . dist_norm)^k_hpe
                            # Clamp dot product to [0, 1] for positive influence
                            grad_orient = np.dot(neighbor_grad, dist_norm)
                            grad_orient = max(0.0, grad_orient)
                            grad_orient_factor = np.power(grad_orient, k_hpe)
                            
                            # View alignment factor for neighbor
                            neighbor_grad_dot_view = np.dot(neighbor_grad, view_direction)
                            neighbor_grad_dot_view_clamped = np.clip(neighbor_grad_dot_view, -1.0, 1.0)
                            neighbor_view_align = np.power(1.0 - neighbor_grad_dot_view_clamped, k_hse)
                            
                            # Neighbor halo potential
                            h_n = grad_orient_factor * neighbor_view_align
                            
                            # Distance-weighted influence
                            sum_influence += h_n / (dist ** 2)
                
                # Apply gradient complement
                halo_field[d, h, w] = sum_influence * (1.0 - current_grad_mag)
                
    # Apply visual appearance
    brightness_mod = -k_b * halo_field
    opacity_mod = k_o * halo_field
    
    return brightness_mod, opacity_mod
```

## Subtopics

### Dual-layer Halo Splatting
A variant that renders the inner core as the primary measured structure and the outer halo as a softer support shell [S9, unofficial]. It uses a slider to tune halo intensity, which can be reduced to zero [S9, unofficial].

### Volumetric Halos
A technique that processes the volume model in view-aligned slices to generate halos using hue changes rather than just brightening/darkening [S1, unofficial]. It classifies structures based on density, direction, and position, places seeds around them, filters the seeds to generate the halo region of influence, and assigns colors/opacities before compositing [S1, unofficial]. Unlike previous techniques, it considers hue changes [S1, unofficial].

### Streamline Haloing
A technique to resolve 3-D structure in overlapping streamlines in a 2-D image using shading and occlusion cues [S10, unofficial]. It renders a streamline twice: first as a wide dark line, and second as a narrower brighter line in front of it, using depth buffer visibility testing [S10, unofficial].

## Operating characteristics
*   **Strengths:** Enhances depth perception effectively, especially for overlapping structures [S5]. View-dependent nature avoids self-obscuration [S5]. Can be applied to any type of data or model [S5].
*   **Limitations:** Computationally intensive due to neighborhood calculations [S5]. May obscure accurate background information [S3, unofficial]. Depth sorting issues can arise with high-complexity features if not handled carefully [S4].
*   **When to Use:** When depth perception of overlapping features is critical and computational resources allow for per-voxel halo computation [S5].
*   **When Not to Use:** When real-time performance is required for large volumes, or when accurate background visibility is more important than depth cues [S3, unofficial][S4].

## Background
Feature halos originated in the context of illustrative volume rendering to enhance depth perception [S1, unofficial]. The technique was proposed by Interrante and Grosch [S1, unofficial][S5] and later generalized by Ebert and Rheingans [S5][S6, unofficial]. The method has been applied to medical volume rendering, flow visualization, and molecular visualization [S1, unofficial][S5][S6, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
[S3] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S4] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
[S5] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S6] Non-Photorealistic Rendering of Volume Models, https://www.cs.umbc.edu/~rheingan/pubs/volillus00.pdf, fetched 2026-10-27 (unofficial)
[S7] Non-Photorealistic Rendering of Volume Models, https://userpages.cs.umbc.edu/ebert/npr/volillus.pdf, fetched 2026-10-27 (unofficial)
[S8] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
[S9] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
[S10] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
