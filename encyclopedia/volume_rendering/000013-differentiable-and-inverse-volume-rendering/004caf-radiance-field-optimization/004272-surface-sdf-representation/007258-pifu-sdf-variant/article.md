# PIFu (SDF variant)
Also called: SDF variant of PIFu

## Overview
PIFu (SDF variant) adapts the original pixel-aligned PIFu architecture by replacing the volume occupancy field with a Signed Distance Function (SDF) to describe human shape, providing more informative geometric priors than binary occupancy [S1]. It additionally predicts an RGB field for texture and estimates ambient light and surface reflectivity parameters to enable relighting in novel scenes [S1]. It differs from the original PIFu by using SDFs instead of occupancy fields [S1], and builds on the parent family's SDF-to-density conversion for differentiable volume rendering [10778-surface-sdf-representation.md].

## How it works
**Inputs and Outputs:**
*   **Input:** A single RGB image of a human [S1].
*   **Output:** A 3D implicit SDF field $f(\mathbf{x})$ representing the signed distance to the surface, an RGB field for texture, and parameters for ambient light and surface reflectivity [S1].

**Data Structures:**
*   **SDF Network:** A neural network mapping 3D coordinates $\mathbf{x}$ to a scalar SDF value $f(\mathbf{x})$ [S1].
*   **RGB Field:** A neural network mapping 3D coordinates $\mathbf{x}$ to an RGB color vector [S1].
*   **Lighting Parameters:** Scalars/vectors for ambient light intensity and surface reflectivity coefficients for lit and unlit conditions [S1].
*   **Feature Map:** A 2D tensor extracted from encoding the input RGB image [S1].

**Method Steps:**
1.  **Image Encoding:** The input RGB image is encoded by an encoder to obtain a feature map [S1].
2.  **Pixel Alignment (Feature Fusion):** For a query 3D point $\mathbf{x}$, its weak perspective camera projection is mapped to 2D image coordinates [S1]. The corresponding pixel features from the encoded feature map are extracted and fused with the 3D position $\mathbf{x}$ as input to the implicit function [S1].
3.  **SDF Prediction:** The implicit function predicts the SDF value $f(\mathbf{x})$ for the query point [S1]. The surface is defined at the zero-level set $f(\mathbf{x}) = 0$ [G].
4.  **Texture Prediction:** The RGB field predicts the albedo/texture color at $\mathbf{x}$ [S1].
5.  **Lighting Estimation:** The network estimates ambient light and surface reflectivity color for both lit and unlit conditions to allow relighting [S1].
6.  **Supervision:** The network is supervised using the 2D image pixels and the corresponding 3D vertices' positions [S1].
7.  **Volume Rendering:** The SDF is converted to volume density using the parent family's logistic sigmoid CDF formulation, and colors are accumulated via standard volume rendering [10778-surface-sdf-representation.md].

**Formulas:**
*   Surface Normal: $\mathbf{n} = \nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$ [G, derived from parent principles].
*   SDF Condition: $f(\mathbf{x}) < 0$ (inside), $f(\mathbf{x}) > 0$ (outside) [G, standard SDF definition].
*   Density Conversion: $\sigma(t) = \phi_s(f(\mathbf{p}(t))) \cdot \|f'(\mathbf{p}(t))\|$ [G, standard SDF-to-density].

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Memory Limits:** Low input image resolution due to hardware memory limits makes high-precision reconstruction difficult [S1].
*   **Single View Ambiguity:** Reconstruction quality for areas not visible in the single input view relies heavily on the generalization capability of the image encoder and the SDF prior [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_sdf_family(rays_o, rays_d, sdf_mlp, color_mlp, s, num_samples):
    """
    rays_o: list of [x, y, z] camera origins
    rays_d: list of [x, y, z] camera directions
    s: sharpness parameter
    """
    rendered_colors = []
    for o, d in zip(rays_o, rays_d):
        # 1. Ray Sampling
        t_samples = [i / (num_samples - 1) for i in range(num_samples)]
        points = [[o[j] + d[j] * t for j in range(3)] for t in t_samples]
        
        # 2. SDF and Gradient Evaluation
        sdf_vals = [sdf_mlp(p)[0] for p in points]
        normals = []
        for i, p in enumerate(points):
            eps = 1e-5
            df_dx = (sdf_mlp([p[0]+eps, p[1], p[2]])[0] - sdf_mlp([p[0]-eps, p[1], p[2]])[0]) / (2*eps)
            df_dy = (sdf_mlp([p[0], p[1]+eps, p[2]])[0] - sdf_mlp([p[0], p[1]-eps, p[2]])[0]) / (2*eps)
            df_dz = (sdf_mlp([p[0], p[1], p[2]+eps])[0] - sdf_mlp([p[0], p[1], p[2]-eps])[0]) / (2*eps)
            g = [df_dx, df_dy, df_dz]
            norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2) + 1e-5
            normals.append([g[0]/norm, g[1]/norm, g[2]/norm])
            
        # 3. Alpha Computation
        def phi_s(x):
            return 1.0 / (1.0 + math.exp(-s * x))
            
        alphas = []
        for i in range(len(sdf_vals) - 1):
            phi_curr = phi_s(sdf_vals[i])
            phi_next = phi_s(sdf_vals[i+1])
            alpha = max((phi_curr - phi_next) / (phi_curr + 1e-5), 0.0)
            alphas.append(alpha)
            
        # 4. Color Computation
        colors = []
        for i in range(len(alphas)):
            t_mid = (t_samples[i] + t_samples[i+1]) / 2.0
            p_mid = [o[j] + d[j] * t_mid for j in range(3)]
            n_mid = [(normals[i][j] + normals[i+1][j])/2.0 for j in range(3)]
            color = color_mlp(p_mid, d, n_mid)
            colors.append(color)
            
        # 5. Volume Rendering
        transmittance = 1.0
        rendered_color = [0.0, 0.0, 0.0]
        for i in range(len(alphas)):
            weight = transmittance * alphas[i]
            rendered_color = [rendered_color[j] + weight * colors[i][j] for j in range(3)]
            transmittance *= (1.0 - alphas[i])
        rendered_colors.append(rendered_color)
    return rendered_colors
```

## Subtopics

### Geo-PIFu
A geometry-aligned variant that improves upon PIFu by fusing 3D geometry with 2D pixels as feature vectors, performing better for areas not visible in a single view [S1]. It uses 3D U-Nets to promote pixel features to voxel features, then feeds the weak perspective camera projection of a 3D point to the 2D image and a 2D encoding vector into an implicit function to describe the contour [S1]. It has an order of magnitude lower parameter count than PIFuHD [S1].

### PIFuHD
A multi-level representation strategy based on PIFu that produces more detailed results by using a coarse network for global information and a fine network for local details, solving memory limit problems [S1]. The coarse PIFu uses a normal graph of pre-estimated front-side and back-side as additional input [S1]. The fine PIFu calculates occupancy using 3D embedding features extracted from the coarse-level network rather than absolute depth values [S1]. The fine network is trained by clipping the image to solve the memory limit problem [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Limited by hardware memory, particularly for high-resolution inputs [S1]. PIFuHD addresses this via image clipping and multi-level processing [S1].
*   **Performance:** PIFuHD produces more detailed results than PIFu [S1]. Geo-PIFu works better for areas not visible in a single view and has an order of magnitude lower parameter count than PIFuHD [S1].
*   **Strengths:** Enables relighting via estimated lighting parameters; SDF provides better geometric continuity than occupancy [S1].
*   **Limitations:** Single-view input limits geometric fidelity for occluded regions; original PIFu resolution is constrained by memory [S1].
*   **When to use:** When single-view human reconstruction with relighting capability is required and computational resources allow for the specific variant (e.g., PIFuHD for detail, Geo-PIFu for efficiency) [S1].
*   **When not to use:** When multi-view consistency is critical or when high-fidelity geometry is required for heavily occluded views without additional priors [G].

## Background
PIFu was originally proposed by Saito et al. [S1]. The SDF variant was introduced by Alldieck et al. [S1], who argued that SDF is more informative than the occupancy field and remade PIFu to use SDF for shape description [S1]. The survey notes that four SDF networks are used for describing the body, left hand, right hand, and facial expressions respectively [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
