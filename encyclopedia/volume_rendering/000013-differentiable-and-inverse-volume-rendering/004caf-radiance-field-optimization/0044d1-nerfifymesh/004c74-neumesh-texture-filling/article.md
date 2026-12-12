# NeuMesh Texture Filling
Also called: Sliding-window texture filling, Texture Filling

## Overview
NeuMesh Texture Filling edits the appearance of a selected region on a textured 3D mesh within a NeuMesh framework by transferring texture characteristics from a pre-trained template [S1]. It performs localized artistic editing while keeping the geometry and appearance of other parts unchanged [S1]. Unlike [NeRFifyMesh](11365-nerfifymesh.md), which generates a ground-truth radiance field from scratch, this method modifies an existing model by binding a new radiance decoder to the edited area and fusing it with the original model using inverse distance weighting to ensure smooth transitions [S1].

## How it works
**Inputs:**
1. A pre-trained NeuMesh model containing geometry, original texture codes, and an original radiance decoder [S1].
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
def neu_mesh_texture_filling(mesh, target_uv_map, template_patch, original_decoder):
    def get_uv_boundary(uv_map):
        return list(uv_map.boundary) if hasattr(uv_map, 'boundary') else list(uv_map)
        
    def copy_weights(decoder):
        return Decoder(decoder.weights, decoder.biases)
        
    # Step 1: Identify target vertices from UV map
    target_vertices = [v for v in mesh.vertices if v.uv in target_uv_map]
    
    # Step 2 & 3: Sliding-window filling and code assignment
    for v in target_vertices:
        k = 3
        template_uvs = template_patch.uv_coords
        template_codes = template_patch.texture_codes
        distances = [math.sqrt(sum((v.uv[i] - tu[i])**2 for i in range(len(v.uv)))) for tu in template_uvs]
        nearest_indices = sorted(range(len(distances)), key=lambda i: distances[i])[:k]
        
        # Barycentric interpolation of texture codes
        interp_weights = [1.0 / (distances[i] + 1e-6) for i in nearest_indices]
        total_interp = sum(interp_weights)
        interp_weights = [w / total_interp for w in interp_weights]
        v.texture_code = [sum(interp_weights[j] * template_codes[nearest_indices[j]][c] for j in range(k)) for c in range(len(template_codes[0]))]
        
    # Step 4: Decoder binding
    # Bind a new radiance decoder copied from the template's decoder
    # because target and template texture codes do not share the same latent radiance space
    new_decoder = copy_weights(template_patch.decoder)
    
    # Step 5: Color fusion query function
    def query_color(point, direction):
        is_in_target = point.uv in target_uv_map
        color_new = new_decoder(point.texture_code, direction) if is_in_target else None
        color_orig = original_decoder(point.texture_code, direction)
        
        if is_in_target:
            boundary_uvs = get_uv_boundary(target_uv_map)
            dist = min(math.sqrt(sum((point.uv[i] - bu[i])**2 for i in range(len(point.uv)))) for bu in boundary_uvs)
            # Inverse distance weighting for smooth transition
            fusion_weight = 1.0 / (dist + 1e-6)
            # Normalize weights for blending
            w_new = fusion_weight / (fusion_weight + 1.0)
            w_orig = 1.0 / (fusion_weight + 1.0)
            return w_new * color_new + w_orig * color_orig
        else:
            return color_orig
            
    # Update mesh
    mesh.decoder = query_color
    return mesh
```

**Parameters:**
- **Template Size:** Typically a small squared patch with ~10 vertices [S1].
- **Optimizer:** Adam optimizer [S1].
- **Learning Rate:** Fixed learning rate for optimization, as per the original NeuMesh paper [S1].

**Edge Cases and Pitfalls:**
- **Latent Space Mismatch:** The target texture code and template texture code do not share the same latent radiance space, necessitating the binding of a new decoder [S1].
- **Boundary Artifacts:** Without inverse distance weighting, sharp discontinuities may appear at the boundary of the edited area [S1].
- **UV Unwrapping Quality:** Poor UV unwrapping can lead to distorted texture transfer [S1].

## Subtopics

### NeRF-Tex
NeRF-Tex combines NeRF with a 2D neural texture on an underlying 3D mesh, conditioned on user-defined parameters for artistic editability [S2, unofficial]. It allows artists to control the appearance of the scene through these parameters [S2, unofficial]. Unlike NeuMesh Texture Filling, which uses a sliding-window approach with a pre-trained template, NeRF-Tex uses continuous neural textures and explicit user parameters [S2, unofficial]. It is chosen when fine-grained, parameter-driven artistic control is required rather than template-based transfer [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Allows localized editing without retraining the entire model; smooth transitions via inverse distance weighting [S1].
- **Limitations:** Requires a pre-trained NeuMesh model and a suitable texture template; dependent on UV unwrapping quality [S1].
- **When to use:** When editing specific regions of a textured mesh in a NeRF with a desired appearance from a template [S1].
- **When not to use:** When global editing or parameter-driven control is needed (use NeRF-Tex instead) [S2, unofficial].

## Background
NeuMesh Texture Filling was introduced in the paper "NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing" [S1]. It builds on the NeuMesh framework, which learns disentangled neural mesh-based implicit fields for geometry and texture [S1]. The method addresses the need for precise 3D texture editing by leveraging a sliding-window technique and decoder fusion [S1].

## Sources
[S1] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
