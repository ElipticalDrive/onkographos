# Isotropic Texture Synthesis

Also called: 2D Texture Synthesis for Volumetric Impression

## Overview
Isotropic Texture Synthesis generates a 3D volumetric impression by applying standard 2D texture synthesis algorithms to cross-sectional slices, assuming the material has a uniform distribution in 3D space with no dependency on position or orientation [S1]. It differs from oriented or layered synthesis methods by ignoring local flow vectors or depth gradients, making it suitable for materials like sponges or sausages where cross-sections appear statistically similar regardless of cut location or angle [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D reference image containing the desired texture pattern and a selected region within that image [S1].
*   **Output:** A synthesized 2D texture image representing the cross-section [S1]. This 2D image is implicitly treated as the texture for any cross-section of the target 3D volume [S1].

**Data Structures:**
*   **Reference Image:** A 2D raster image where the user selects a rectangular region to serve as the exemplar [S1].
*   **Synthesized Texture:** A 2D raster image of the same dimensions as the selected region [S1].

**Steps:**
1.  **Select Reference Region:** Identify a rectangular region in the original 2D reference image that exhibits the desired isotropic texture properties [S1].
2.  **Apply 2D Synthesis Algorithm:** Use a standard 2D texture synthesis algorithm to generate a new texture image based on the selected region [S1]. Common algorithms include Wei and Levoy (2000), Cohen et al. (2003), and Kwatra et al. (2003) [S1].
3.  **Assign to Cross-Sections:** The resulting synthesized 2D texture is used as the appearance for any cross-section of the 3D model [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def synthesize_isotropic_texture(reference_image, selected_region):
    """Synthesizes an isotropic texture for volumetric impression."""
    x, y, w, h = selected_region
    exemplar = reference_image[y:y+h, x:x+w]
    out_h, out_w = len(exemplar), len(exemplar[0])
    synthesized = [[0.0] * out_w for _ in range(out_h)]
    patch_size = 3
    for i in range(out_h):
        for j in range(out_w):
            # Extract target patch from synthesized area, handling boundaries [G]
            target = extract_patch(synthesized, i, j, patch_size)
            # Find best matching patch in exemplar using Euclidean distance [G]
            best = find_best_match(exemplar, target, patch_size)
            # Copy best patch to output
            for pi in range(patch_size):
                for pj in range(patch_size):
                    if i + pi < out_h and j + pj < out_w:
                        synthesized[i + pi][j + pj] = best[pi][pj]
    return synthesized

def extract_patch(grid, i, j, size):
    patch = []
    for pi in range(size):
        row = []
        for pj in range(size):
            r = min(max(i + pi, 0), len(grid) - 1)
            c = min(max(j + pj, 0), len(grid[0]) - 1)
            row.append(grid[r][c])
        patch.append(row)
    return patch

def find_best_match(exemplar, target, size):
    best_patch = [row[:] for row in exemplar[0:size]]
    min_dist = float('inf')
    for i in range(len(exemplar) - size + 1):
        for j in range(len(exemplar[0]) - size + 1):
            dist = 0.0
            for pi in range(size):
                for pj in range(size):
                    diff = exemplar[i + pi][j + pj] - target[pi][pj]
                    dist += diff * diff
            if dist < min_dist:
                min_dist = dist
                best_patch = [row[:] for row in exemplar[i:i+size]]
    return best_patch
```

**Edge Cases and Pitfalls:**
*   **Inconsistency:** There is no guarantee that cutting the same 3D model at the same cross-section twice will yield the exact same image [S1]. This is an accepted limitation because the goal is a volumetric impression rather than consistent volumetric data [S1].
*   **Reference Cube:** The "reference cube" mentioned in the system is only for user feedback and does not store the actual volumetric data [S1].

## Subtopics

### [Cross-section Texture Synthesis with Flow Vectors](13944-cross-section-texture-synthesis-with-flow-vectors.md)
This method synthesizes internal textures for 3D models by generating cross-sectional images on demand using 2D reference images, rather than storing explicit 3D volumetric data. It solves the problem of manually defining complex internal structures for volumetric illustrations by mapping pixels from a 2D control map (containing flow vectors) to a reference volume, ensuring the synthesized texture matches the local neighborhood structure and orientation defined by the flow. Unlike [Isotropic Texture Synthesis](13939-isotropic-texture-synthesis.md), which assumes uniform distribution without orientation dependency, this method supports layered and oriented textures by using flow vectors to guide the sampling geometry in the reference volume.

## Operating characteristics
*   **Performance:** The 2D approach is significantly faster than volumetric texture synthesis techniques [S1].
*   **Quality:** The quality of the resulting volume is considered sufficient for conveying a volumetric impression, whereas alternative volumetric synthesis methods were found to have unsatisfactory quality [S1].
*   **Scope:** The method is strictly for isotropic materials and does not model depth variation or directional orientation [S1]. It is not suitable when consistent volumetric data is required across multiple cuts [S1].

## Background
Isotropic Texture Synthesis was introduced in the context of volumetric illustration systems [S1]. The method was developed as a simpler and more efficient alternative to volumetric texture synthesis techniques, such as Wei’s [2001] method, which were deemed too slow and produced unsatisfactory results when used to synthesize reference volumes from side/top face specifications [S1]. The approach leverages established 2D texture synthesis algorithms (Wei and Levoy 2000; Cohen et al. 2003; Kwatra et al. 2003) to create a volumetric impression without explicitly generating 3D data [S1].

## Sources
[S1] Volumetric illustration, https://doi.org/10.1145/1186562.1015723, fetched 2026-10-30
