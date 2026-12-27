# Heuristic Billboard Texture Generation
Also called: Billboard Texture Generation, Heuristic Texel Selection for Billboards

## Overview
Heuristic Billboard Texture Generation is a method for creating view-dependent textures for volumetric cells (billboards) by selecting texels from input images based on a heuristic that compares cell and pixel transparencies, thereby avoiding the blurring associated with simple projection [S1]. It sets itself apart from its sibling [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by explicitly optimizing texel selection per billboard using transparency metrics rather than uniform slicing, and from [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) by relying on pre-computed cell transparencies and stencil-buffer tracking rather than direct ray-marching accumulation during texture creation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images, each with RGBA channels; a volumetric representation consisting of cells $c$, each with an estimated transparency $t_c$ and opacity $\alpha_c$; and a camera projection model [S1].
*   **Outputs:** For each cell $c$ and each input image $i$, an $M \times M$ RGBA texture $T_{c,i}$ representing the billboard for that cell in that view [S1].

**Data Structures:**
1.  **Image Copy ($C_i$):** A copy of the original RGBA image $i$ [S1]. Each pixel $p$ in $C_i$ stores:
    *   `RGB`: Color values [S1].
    *   `Alpha`: Original alpha value $\alpha_p$ (used for the final texture's alpha channel) [S1].
    *   `Age`: Integer field, initialized to 0 [S1].
    *   `t_curr`: Running transparency value, initialized to $t_p = 1 - \alpha_p$ [S1].
2.  **Stencil Buffer State ($N_{curr}$):** An integer grid tracking the number of billboards not yet rendered at each pixel [S1]. Initialized by rendering all billboards to the stencil buffer to count unrendered cells [S1].
3.  **Billboard Texture ($T$):** An $M \times M$ RGBA texture [S1]. RGB values are taken from modified pixels in $C_i$; the A value is taken from the original alpha image $\alpha_p$ [S1].

**Parameters:**
*   $M$: Resolution dimension of the square billboard texture ($M \times M$) [S1].
*   $\alpha_c$: Opacity of cell $c$ [S1].
*   $t_c$: Transparency of cell $c$ [S1].
*   $t_p$: Transparency of a pixel $p$ in the alpha image, $t_p = 1 - \alpha_p$ [S1].

**Algorithm Steps:**
1.  **Initialization:** For each input image $i$:
    *   Create a copy $C_i$ of the RGBA image [S1].
    *   Initialize $N_{curr}$ at each pixel by rendering all billboards to the stencil buffer (counting unrendered cells) [S1].
    *   Initialize $t_{curr}$ at each pixel to $t_p$ [S1].
    *   Initialize `Age` at each pixel to 0 [S1].
2.  **Processing Cells:** Iterate through each cell $c$ in front-to-back order:
    *   **Projection:** Find the projected region $R$ of cell $c$ in the image copy $C_i$ [S1].
    *   **Resampling:** Create a resampled $M \times M$ texture $T$ from $C_i$ corresponding to region $R$ [S1].
    *   **Heuristic Calculation:** For each texel in $T$, calculate its importance $H_t$ using the formula:
        $$ H_t = \frac{1}{|t_{curr} - t_c^{N_{curr}}|} $$
        where $t_{curr}$ is the current running transparency of the corresponding pixel, $t_c$ is the cell transparency, and $N_{curr}$ is the number of unrendered cells at that pixel [S1]. Higher $H_t$ indicates $t_{curr}$ is close to the estimated cumulative transparency $t_c^{N_{curr}}$ [S1].
    *   **Sorting:** Sort the texels of $T$ by `Age` (ascending) and then by $H_t$ (descending) [S1].
    *   **Selection:** Select the first $\lfloor \alpha_c \cdot M \cdot M_c \rfloor$ texels to be used on the billboard, where $M_c$ is a constant factor from the source notation [S1].
    *   **Update Transparency:** For pixels in $R$ corresponding to the selected texels, update $t_{curr}$ by dividing by $t_c$:
        $$ t_{curr} = \frac{t_{curr}}{t_c} $$
        This "removes" the influence of the current cell from the running transparency estimate [S1].
    *   **Texture Generation:** Replace the selected pixels in $C_i$ using texture generation (interpolating neighboring pixels) to mark them as used [S1]. The RGB values for the final billboard texture $T_{c,i}$ are taken from these selected pixels [S1]. The A value is taken from the original $\alpha_p$ [S1].
    *   **Age Increment:** For remaining pixels in $R$ (those not selected), increment their `Age` field by 1 [S1]. This increases their chance of being selected for subsequent cells [S1].
    *   **Decrement Counter:** For all pixels in region $R$, decrement $N_{curr}$ by 1 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def heuristic_billboard_generation(images, cells, M):
    # Initialize N_curr grid by rendering all billboards to stencil buffer [G]
    N_curr = [[0] * images[0].width for _ in range(images[0].height)]
    billboards = {}

    for i, image in enumerate(images):
        # Create copy Ci with additional state fields
        Ci = []
        for y in range(image.height):
            row = []
            for x in range(image.width):
                row.append({
                    'rgb': image.data[y][x][:3],
                    'alpha': image.data[y][x][3],
                    'age': 0,
                    't_curr': 1.0 - image.data[y][x][3]
                })
            Ci.append(row)

        # Process each cell front-to-back
        for c in sorted(cells, key=lambda cell: cell.z):
            # Find projected region R of cell c in Ci [G]
            R = get_projected_region(c, image.width, image.height)

            # Create resampled M x M texture T from Ci for region R [G]
            T = resample_region_to_MxM(Ci, R, M)

            # Calculate importance Ht for each texel in T
            for ty in range(M):
                for tx in range(M):
                    texel = T[ty][tx]
                    px, py = texel['src_x'], texel['src_y']
                    estimated_cum = c.t_c ** N_curr[py][px]
                    denom = abs(texel['t_curr'] - estimated_cum)
                    texel['Ht'] = float('inf') if denom == 0 else 1.0 / denom

            # Sort texels by age (asc) then Ht (desc)
            flat_texels = [T[ty][tx] for ty in range(M) for tx in range(M)]
            flat_texels.sort(key=lambda t: (t['age'], -t['Ht']))

            # Select number of texels based on cell opacity
            num_select = math.floor(c.alpha_c * M * M_c)
            selected = flat_texels[:num_select]
            selected_ids = set(id(t) for t in selected)

            # Update t_curr and mark pixels
            for texel in selected:
                px, py = texel['src_x'], texel['src_y']
                if c.t_c != 0:
                    Ci[py][px]['t_curr'] /= c.t_c
                else:
                    Ci[py][px]['t_curr'] = 0.0  # Guard against division by zero [G]

            # Generate texture for this billboard
            billboard_rgb = [[None] * M for _ in range(M)]
            billboard_alpha = [[0] * M for _ in range(M)]
            for ty in range(M):
                for tx in range(M):
                    texel = T[ty][tx]
                    px, py = texel['src_x'], texel['src_y']
                    if id(texel) in selected_ids:
                        billboard_rgb[ty][tx] = Ci[py][px]['rgb']
                        billboard_alpha[ty][tx] = image.data[py][px][3]
                    else:
                        billboard_alpha[ty][tx] = image.data[py][px][3]

            # Texture generation for unselected pixels (simple interpolation) [S1]
            fill_unselected_pixels(billboard_rgb, M)

            billboards[(c, i)] = (billboard_rgb, billboard_alpha)

            # Update remaining pixels
            for texel in flat_texels:
                px, py = texel['src_x'], texel['src_y']
                if id(texel) not in selected_ids:
                    Ci[py][px]['age'] += 1
                N_curr[py][px] -= 1

    return billboards
```

**Edge Cases and Pitfalls:**
*   **Random Selection:** Random selection of texels yields unsatisfactory results; the heuristic importance metric is required for quality [S1].
*   **Unselected Pixels:** Some pixels may remain unselected, but this does not appear to cause significant artifacts [S1].
*   **Texture Generation:** The method uses simple interpolation for unselected pixels [S1].
*   **Division by Zero:** If $t_c = 0$, division in $t_{curr}$ update is undefined [G].
*   **Denominator Zero:** If $t_{curr} == t_c^{N_{curr}}$, $H_t$ becomes infinite [G].

## Subtopics

### [Microfacet Billboard Rendering with Dependent Texturing](24492-microfacet-billboard-rendering-with-dependent-texturing.md)
A hardware-accelerated variant that uses dependent texturing to map 3D voxel positions to 2D camera images during rendering, rather than pre-computing view-dependent textures via transparency heuristics.

## Operating characteristics
*   **Time Complexity:** The method requires iterating through all cells and all input images [G]. For each cell-image pair, it involves projection, resampling, sorting $M^2$ texels, and updating pixel states [G]. Sorting dominates the per-cell cost at $O(M^2 \log M)$ [G]. Total complexity is $O(N_{cells} \cdot N_{images} \cdot M^2 \log M)$ [G].
*   **Memory Complexity:** Storing $N_{cells} \cdot N_{images}$ textures of size $M^2$ RGBA [G]. The source notes that uncompressed textures require significant memory, and dissociating alpha from RGB and packing non-intersecting alphas can reduce memory to ~45% of the original uncompressed size (e.g., 100Mb to 45Mb) [S1].
*   **Strengths:** Avoids blurring associated with simple projection by selecting optimal texels based on transparency heuristics [S1].
*   **Limitations:** Requires pre-computation of cell transparencies and stencil buffer passes. Memory intensive for large trees without compression [S1]. Relies on accurate alpha images and cell transparency estimates [S1].
*   **When to Use:** When rendering volumetric cells from photographs and blurring from simple projection is unacceptable [S1].

## Background
Heuristic Billboard Texture Generation was introduced in the context of volumetric reconstruction and interactive rendering of trees from photographs [S1]. The method was developed to overcome the blurring problem associated with simple projection of cell textures to images [S1].

## Sources
[S1] Volumetric reconstruction and interactive rendering of trees from photographs, https://doi.org/10.1145/1015706.1015785, fetched 2026-10-26
