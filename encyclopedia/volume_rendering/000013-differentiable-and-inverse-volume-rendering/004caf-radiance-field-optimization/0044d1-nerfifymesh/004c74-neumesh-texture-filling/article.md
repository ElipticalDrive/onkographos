# NeuMesh Texture Filling
Also called: Sliding-window texture filling, Texture Filling

## Overview
NeuMesh Texture Filling edits the appearance of a selected region on a textured 3D mesh within a NeuMesh framework by transferring texture characteristics from a pre-trained template [S1]. It performs localized artistic editing while keeping the geometry and appearance of other parts unchanged [S1]. Unlike [NeRFifyMesh](11365-nerfifymesh.md), which generates a ground-truth radiance field from scratch, this method modifies an existing model by binding a new radiance decoder to the edited area and fusing it with the original model using inverse distance weighting to ensure smooth transitions [S1].

## How it works
**Inputs:**
1. A pre-trained NeuMesh model providing the original geometry, texture codes, and radiance decoder [S1].
2. A target UV-map of the selected area to be edited, obtained by unwrapping the target vertices in Blender [S1].
3. A texture template from a pre-trained NeuMesh model, typically a small squared patch with ~10 vertices representing a specific material [S1].

**Outputs:**
1. An edited NeuMesh model where the target area exhibits the template's appearance, smoothly blended with the original model [S1].

**Data Structures:**
- **Texture Codes:** A latent vector associated with each vertex or query point that encodes local geometric and textural information [S1].
- **Radiance Decoder:** A neural network (MLP) that maps texture codes and viewing directions to color values [S1].
- **UV Coordinates:** 2D coordinates mapping 3D mesh vertices to the 2D texture space [S1].

**Steps:**
1. **UV Unwrapping:** Obtain the target UV-map for the selected vertices of the mesh using a standard 3D modeling tool (e.g., Blender) [S1].
2. **Template Selection:** Select a texture template from a pre-trained NeuMesh model [S1].
3. **Sliding-Window Filling:** Repeatedly fill the target UV-map with the texture template in a sliding-window manner [S1].
4. **Code Assignment:** Assign texture codes to the target vertices by interpolating the codes from the selected template [S1].
5. **Decoder Binding:** Bind a new radiance decoder to the target area, copied from the pre-trained model, because the target and template texture codes do not share the same latent radiance space [S1].
6. **Color Fusion:** For query points near the boundary of the edited area that have texture codes or decoders from different sources, fuse the color contributions from the different decoders using inverse distance weighting to ensure a smooth transition [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def neu_mesh_texture_filling(mesh, target_uv_map, template_patch, original_decoder):
    # Step 1 & 2: Identify target vertices and template data
    target_vertices = [v for v in mesh.vertices if v.uv in target_uv_map]
    template_uvs = template_patch.uv_coords
    template_codes = template_patch.texture_codes
    template_decoder = template_patch.decoder

    # Step 3 & 4: Sliding-window filling and code assignment via inverse-distance interpolation
    for v in target_vertices:
        # Compute distances to all template vertices
        dists = [math.sqrt(sum((v.uv[i] - tu[i])**2 for i in range(len(v.uv)))) for tu in template_uvs]
        # Inverse distance weighting for interpolation
        weights = [1.0 / (d + 1e-6) for d in dists]
        total_w = sum(weights)
        weights = [w / total_w for w in weights]
        # Interpolate texture code
        v.texture_code = [sum(weights[j] * template_codes[j][c] for j in range(len(template_codes))) for c in range(len(template_codes[0]))]

    # Step 5: Decoder binding
    # Copy weights from template decoder because latent spaces differ
    new_decoder = MLP(template_decoder.weights, template_decoder.biases)

    # Step 6: Color fusion query function
    def query_color(point, direction):
        is_in_target = point.uv in target_uv_map
        # Evaluate decoders
        color_new = new_decoder(point.texture_code, direction) if is_in_target else None
        color_orig = original_decoder(point.texture_code, direction)

        if is_in_target:
            # Compute distance to UV boundary
            boundary_uvs = target_uv_map.boundary
            dist_to_boundary = min(math.sqrt(sum((point.uv[i] - bu[i])**2 for i in range(len(point.uv)))) for bu in boundary_uvs)
            # Inverse distance weighting for smooth transition
            w_new = 1.0 / (dist_to_boundary + 1e-6)
            w_orig = 1.0
            return (w_new * color_new + w_orig * color_orig) / (w_new + w_orig)
        return color_orig

    # Apply to mesh
    mesh.decoder = query_color
    return mesh

class MLP:
    def __init__(self, weights, biases):
        self.weights = weights
        self.biases = biases
    def __call__(self, code, direction):
        # Standard neural network forward pass: color = MLP(code, direction) [G]
        return [sum(w * c for w, c in zip(self.weights[0], code))]
```

**Parameters:**
- **Template Size:** Typically a small squared patch with ~10 vertices [S1].
- **Optimizer:** Adam optimizer [S1].
- **Learning Rate:** Fixed learning rate for optimization, as per the original NeuMesh paper [S1].

**Edge Cases and Pitfalls:**
- **Latent Space Mismatch:** The target texture code and template texture code do not share the same latent radiance space, necessitating the binding of a new decoder [S1].
- **Boundary Artifacts:** Without inverse distance weighting, sharp discontinuities may appear at the boundary of the edited area [S1].

## Subtopics

### NeRF-Tex
NeRF-Tex combines NeRF with a 2D neural texture on an underlying 3D mesh, conditioned on user-defined parameters for artistic editability [S2, unofficial]. It allows artists to control the scene appearance through these parameters [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Allows localized editing without retraining the entire model; smooth transitions via inverse distance weighting [S1].
- **Limitations:** Requires a pre-trained NeuMesh model and a suitable texture template [S1].
- **When to use:** When editing specific regions of a textured mesh in a NeRF with a desired appearance from a template [S1].
- **When not to use:** Not given in the sources.

## Background
NeuMesh Texture Filling was introduced in the paper "NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing" [S1]. The method addresses the need for precise 3D texture editing by leveraging a sliding-window technique and decoder fusion [S1].

## Sources
[S1] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
