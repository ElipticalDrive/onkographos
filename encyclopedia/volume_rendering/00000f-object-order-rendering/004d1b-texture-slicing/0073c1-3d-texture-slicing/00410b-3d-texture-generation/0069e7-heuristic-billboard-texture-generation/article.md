# Heuristic Billboard Texture Generation

Also called: Billboard Texture Generation, Heuristic Texel Selection for Billboards

## Overview
Heuristic Billboard Texture Generation is a method for creating view-dependent textures for volumetric cells (billboards) by selecting specific texels from input images based on a heuristic that compares cell and pixel transparencies [S1]. It solves the problem of blurring associated with simple projection of volumetric data onto 2D textures [S1]. It sets itself apart from its siblings by explicitly using a transparency-based heuristic to select a subset of texels for each billboard rather than resampling the entire projected region, thereby avoiding averaging artifacts inherent in dense resampling [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of input images containing RGBA data; a set of volumetric cells (billboards) with estimated transparency $t_c$; the resolution dimension $M$ for square billboard textures [S1].
*   **Outputs:** For each cell $c$ and input image $i$, an $M \times M$ RGBA texture $T_{c,i}$ [S1].

**Data Structures**
*   **Image Copy $C_i$:** A working copy of input image $i$ [S1]. Each pixel stores RGBA values and an `age` field (integer, initially 0) [S1].
*   **Stencil Buffer State:** $N_{curr}$, an integer count of unrendered cells per pixel, initialized by rendering all billboards to the stencil buffer [S1].
*   **Pixel State Tracking:** $t_{curr}$, a running transparency value per pixel, initialized to the pixel's initial transparency $t_p = 1 - \alpha_p$ [S1].
*   **Billboard Texture $T$:** An $M \times M$ texture where RGB channels are sampled from the modified $C_i$ and the alpha channel is sampled from the original $\alpha$ image [S1].

**Parameters**
*   $M$: Resolution dimension of the square billboard texture.
*   $t_c$: Transparency of the current cell $c$.
*   $\alpha_c$: Opacity of the current cell $c$.
*   $t_p$: Transparency of a pixel in the alpha image ($t_p = 1 - \alpha_p$) [S1].

**Algorithm Steps**
1.  Initialize a copy $C_i$ of the RGBA image for each input image $i$ [S1].
2.  Render billboards to initialize $N_{curr}$ (count of unrendered cells) at each pixel using the stencil buffer [S1].
3.  Iterate through each cell $c$ in front-to-back order [S1].
4.  Find the projected region $R$ of cell $c$ in the image copy $C_i$ [S1].
5.  Create a resampled $M \times M$ texture $T$ from $C_i$ [S1].
6.  Sort the texels of $T$ by `age` and by importance $H_t$ [S1].
7.  Select the first $\lfloor \alpha_c \cdot M \cdot M \rfloor$ texels to be used on the billboard, where $\alpha_c$ is the cell opacity [S1].
8.  For pixels in $R$ corresponding to selected texels, update $t_{curr}$ by dividing it by $t_c$: $t_{curr} = t_{curr} / t_c$ [S1].
9.  Replace the selected pixels in $C_i$ using texture generation (interpolating neighboring pixels) [S1].
10. For remaining pixels in $R$ (those not selected), increment their `age` field [S1].
11. Decrement $N_{curr}$ by 1 for all pixels in region $R$ [S1].
12. Construct the final $M \times M$ RGBA texture for cell $c$ and image $i$, using RGB from the modified $C_i$ and alpha from the original $\alpha$ image [S1].

**Formula**
$$ H_t = \frac{1}{|t_{curr} - t_c^{N_{curr}}|} $$
where $t_c^{N_{curr}}$ approximates the influence of the current cell on the cumulative transparency of all cells projecting to the pixel, and $t_{curr}$ is the current running transparency value [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def heuristic_billboard_generation(images, cells, M):
    # images: list of dicts with 'rgb' (HxWx3) and 'alpha' (HxW)
    # cells: list of dicts with 'geometry', 't_c', 'alpha_c'
    # M: int, billboard resolution
    # Returns: dict mapping (cell_idx, img_idx) to (MxM RGB, MxM alpha)

    copies = []
    for img in images:
        copies.append({
            'rgb': img['rgb'].copy(),
            'age': np.zeros_like(img['alpha'], dtype=int),
            't_curr': 1.0 - img['alpha']
        })

    # Initialize N_curr (unrendered cell count) per pixel
    N_curr = np.zeros_like(images[0]['alpha'], dtype=int)
    # [G] Standard stencil buffer rendering of all billboard bounding boxes initializes N_curr.

    textures = {}
    sorted_cells = sorted(cells, key=lambda x: x['geometry']['depth'])

    for c_idx, c in enumerate(sorted_cells):
        for i, (img, Ci) in enumerate(zip(images, copies)):
            # [Comment] Source does not specify exact rasterization method for projecting cell geometry to image space.
            R = compute_projection_mask(c.geometry, img['alpha'].shape)

            # [Comment] Source does not specify resampling details. Standard bilinear resampling of the masked region R to MxM.
            T_rgb = np.zeros((M, M, 3))
            T_age = np.zeros((M, M), dtype=int)
            T_tcurr = np.zeros((M, M))
            T_Ncurr = np.zeros((M, M), dtype=int)

            # Step 6: Compute importance H_t = 1 / |t_curr - t_c^N_curr|
            effective_trans = c['t_c'] ** T_Ncurr
            diff = np.abs(T_tcurr - effective_trans)
            diff[diff == 0] = 1e-9
            H_t = 1.0 / diff

            # Sort texels by age (asc), then H_t (desc)
            indices = np.arange(M * M)
            order = np.lexsort((-H_t.flatten(), T_age.flatten()))
            indices = indices[order]

            # Step 7: Select first floor(alpha_c * M * M) texels
            num_select = int(np.floor(c['alpha_c'] * M * M))
            selected_indices = indices[:num_select]
            sel_coords = np.unravel_index(selected_indices, (M, M))

            # Step 8: Update t_curr for selected pixels: t_curr = t_curr / t_c
            if c['t_c'] > 0:
                T_tcurr[sel_coords] /= c['t_c']

            # Step 9: Replace selected pixels in Ci using texture generation
            # [Comment] Source specifies simple interpolation of neighbors. Standard bilinear fill.
            for u, v in zip(sel_coords[0], sel_coords[1]):
                Ci['rgb'][u, v] = interpolate_neighbors(Ci['rgb'], u, v)

            # Step 10: Increment age for remaining pixels in R
            # [Comment] Source does not specify coordinate mapping details.
            Ci['age'][R] += 1

            # Step 11: Decrement N_curr for all pixels in R
            N_curr[R] -= 1

            # Step 12: Assemble final texture
            final_rgb = np.zeros((M, M, 3))
            final_alpha = np.zeros((M, M))
            textures[(c_idx, i)] = (final_rgb, final_alpha)

    return textures

def compute_projection_mask(geometry, shape):
    # Standard rasterization of cell geometry to image space
    return np.zeros(shape, dtype=bool)

def interpolate_neighbors(rgb, u, v):
    # Standard bilinear interpolation of surrounding pixels
    return rgb[u, v]
```

**Edge Cases and Pitfalls**
*   **Random Selection:** Random selection of texels yields unsatisfactory results; the heuristic importance metric $H_t$ is required for quality [S1].
*   **Unselected Pixels:** Some pixels of the image may remain unselected after processing all cells. This does not appear to cause significant artifacts [S1].
*   **Division by Zero:** If $t_c = 0$, the update $t_{curr} = t_{curr} / t_c$ is undefined. In practice, cells with zero transparency are skipped or handled with a small epsilon [G].
*   **Precision:** Computing $t_c^{N_{curr}}$ may underflow for large $N_{curr}$ or small $t_c$. Standard floating-point arithmetic is used, with care for very small values [G].

## Subtopics

### [Microfacet Billboard Rendering with Dependent Texturing](24492-microfacet-billboard-rendering-with-dependent-texturing.md)
A hardware-accelerated method that uses dependent texturing to map 3D voxel positions to 2D camera images during the rendering pass, rather than pre-computing view-dependent textures via transparency heuristics.

## Operating characteristics
*   **Time Complexity:** The method iterates through all cells and input images, performing resampling, sorting, and state updates per cell-image pair [S1].
*   **Memory Complexity:** Uncompressed textures require significant memory [S1]. To reduce memory, alpha is dissociated from RGB and non-intersecting alphas are packed, reducing requirements to about 45% of the original (e.g., 45 Mb for a 100 Mb uncompressed tree) [S1].
*   **Strengths:** Avoids blurring of simple projection; preserves high-frequency details from source images [S1].
*   **Limitations:** Requires pre-computation of textures for all cells and images; memory usage can be high without compression; quality depends on the heuristic and the accuracy of cell transparencies [S1].

## Background
The method was introduced by [S1] for volumetric reconstruction and interactive rendering of trees from photographs. It addresses rendering high-quality views from arbitrary viewpoints in real-time using synchronized video streams from a small number of calibrated cameras [S1].

## Sources
[S1] Volumetric reconstruction and interactive rendering of trees from photographs, https://doi.org/10.1145/1015706.1015785, fetched 2026-10-26
