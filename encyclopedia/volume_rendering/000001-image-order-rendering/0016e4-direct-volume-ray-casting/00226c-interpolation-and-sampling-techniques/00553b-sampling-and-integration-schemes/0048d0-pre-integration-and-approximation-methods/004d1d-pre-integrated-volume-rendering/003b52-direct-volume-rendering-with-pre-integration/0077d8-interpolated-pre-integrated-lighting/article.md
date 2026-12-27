# Interpolated Pre-Integrated Lighting

Also called: Lighting method for pre-integrated volume rendering

## Overview
Interpolated Pre-Integrated Lighting is a lighting method that eliminates discontinuities by linearly interpolating illumination along the view direction between front and back sample planes [S1]. It achieves high-quality lighting effects with pre-integrated volume rendering by approximating lighting along the volume rendering integral through interpolation, avoiding the need for a fully-lit pre-integrated lookup table which is not practical [S1]. Unlike special-case isosurface handling, this method allows an unlimited number of possibly transparent isosurfaces with no ordering problems or lighting discontinuities [S1].

## How it works
### Inputs and Outputs
**Inputs:**
*   Front sample value $i$ and back sample value $j$ for the current ray and sampling slab [S1].
*   Normals $N_i$ and $N_j$ at the two sampling points, looked up or computed [S1].
*   Lighting parameters (light position, view direction, material properties) [G].

**Outputs:**
*   Final pixel color $C_{output}$ and un-weighted opacity $\alpha_{output}$ [S1].

### Data Structures
The method uses two 2D RGBA lookup tables indexed by sample pairs $(i, j)$ [S1]. The front table stores diffusely-lit front-weighted color in $(r, g, b)$ and full pre-integrated opacity in $\alpha$ [S1]. The back table stores diffusely-lit back-weighted color in $(r, g, b)$ and specularly-lit back-weighted result in $\alpha$ [S1]. The $(r, g, b)$ sum of the front-weighted and back-weighted integrals for a given $(i, j)$ pair must equal the unweighted integral [S1].

### Numbered Steps
1. Retrieve front sample value $i$ and back sample value $j$ for the current ray and sampling slab [S1].
2. Look up front-weighted pre-integrated diffuse and specular values and corresponding back-weighted values from the tables indexed by $(i, j)$ [S1].
3. Look up or compute normals $N_i$ and $N_j$ [S1].
4. Multiply each diffuse and specular lighting contribution by the corresponding table value to get diffusely ($Diffuse_i, Diffuse_j$) and specularly ($Specular_i, Specular_j$) lit material for each sample [S1].
5. Calculate front-weighted color $C_i$ and back-weighted color $C_j$ as the sum of the corresponding diffuse and specular colors [S1].
6. Compute output color $C_{output} = C_i + C_j$ [S1].
7. Set output opacity to the un-weighted opacity stored in the front table's $\alpha$ component [S1].

### Formulas
The lookup table computation algorithm has $O(n^2)$ complexity [S1].
1. Unweighted color and opacity for all pairs $(i, j)$:
   $$C_{i \rightarrow j}^1 = A_i C_i + A_{i+1} C_{i+1} + \dots + A_j C_j$$
   $$\alpha_{i \rightarrow j} = A_i + A_{i+1} + \dots + A_j$$
   Where $A_k$ is the opacity and $C_k$ is the color at index $k$ [S1].
2. Globally ramped weighted color integrated over indices $i$ to $j$:
   $$C_{i \rightarrow j}^G = i A_i C_i + (i+1) A_{i+1} C_{i+1} + \dots + j A_j C_j$$ [S1].
3. Front-weighted color $C_{i \rightarrow j}^W$:
   $$C_{i \rightarrow j}^W = \frac{C_{i \rightarrow j}^G - i C_{i \rightarrow j}^1}{j - i}$$ [S1].

### Parameters and Edge Cases
*   **Table Size:** Larger tables reduce interpolation error when sample values fall between discrete entries, making them desirable for accuracy [S1].
*   **Degenerate Input ($i=j$):** The denominator $(j-i)$ becomes zero, representing a zero-thickness slab. This case is handled by returning the single-sample lighting result directly [G].
*   **Rapid Normal Changes:** If normals change rapidly or are poorly defined (e.g., at sharp boundaries between homogeneous materials), the method may introduce minor lighting artifacts compared to special-case isosurface rendering [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed 2D RGBA tables are assumed available: table_front, table_back [G]
def render_slab(i, j, Ni, Nj, light_dir, view_dir, material_ks):
    # Handle degenerate zero-thickness slab [G]
    if i == j:
        L_diff = max(0.0, dot(Ni, light_dir))
        L_spec = pow(max(0.0, dot(reflect(-light_dir, Ni), view_dir)), material_ks)
        front_data = table_front[i, j]
        return front_data[0:3] * L_diff + vec3(front_data[3]) * L_spec, front_data[3]

    # 1. Lookup pre-integrated data from 2D RGBA tables
    front_data = table_front[i, j]
    C_diff_front = front_data[0:3]
    alpha_full = front_data[3]

    back_data = table_back[i, j]
    C_diff_back = back_data[0:3]
    I_spec_back = back_data[3]

    # 2. Derive front specular intensity from packing constraint
    I_spec_front = alpha_full - I_spec_back

    # 3. Compute lighting contributions for front and back normals [G]
    L_diff_i = max(0.0, dot(Ni, light_dir))
    L_spec_i = pow(max(0.0, dot(reflect(-light_dir, Ni), view_dir)), material_ks)
    L_diff_j = max(0.0, dot(Nj, light_dir))
    L_spec_j = pow(max(0.0, dot(reflect(-light_dir, Nj), view_dir)), material_ks)

    # 4. Multiply lighting contributions by table values
    Diffuse_i = C_diff_front * L_diff_i
    Specular_i = vec3(I_spec_front) * L_spec_i
    Diffuse_j = C_diff_back * L_diff_j
    Specular_j = vec3(I_spec_back) * L_spec_j

    # 5. Sum to get weighted colors
    C_i = Diffuse_i + Specular_i
    C_j = Diffuse_j + Specular_j

    # 6. Output
    C_output = C_i + C_j
    alpha_output = alpha_full
    return C_output, alpha_output
```

## Operating characteristics
*   **Complexity:** The lookup table generation has $O(n^2)$ complexity, a significant improvement over the $O(n^3)$ brute-force method [S1].
*   **Performance:** The rendering algorithm is slower than traditional pre-integrated rendering because it requires computing two lighting values per slab and an extra texture read, making it fill-rate dependent [S1].
    *   *Skull Dataset (256³, 512² window):* 4.4 fps with computation masking, 2.2 fps without (vs 5.0/2.6 fps for single-sample) [S1].
    *   *Vortex Dataset (128³, 512² window):* 8.1 fps with masking, 5.4 fps without (vs 10.5/8.1 fps for single-sample) [S1].
*   **Strengths:** Eliminates lighting discontinuities at transparent boundaries; supports unlimited transparent isosurfaces; high-quality lighting effects comparable to isosurface rendering for smooth surfaces [S1].
*   **Limitations:** Fill-rate dependent; slightly slower than standard pre-integration; potential artifacts at sharp material boundaries with rapidly changing normals [S1].

## Background
The method was introduced by [S1] as a solution to the lighting problem in pre-integrated volume rendering. Standard pre-integration computes lighting for a single sample, which can introduce discontinuities [S1]. This method approximates the lighting integral by interpolating between front and back samples, analogous to Gouraud shading but applied to pre-integrated volumes [S1]. It builds on the concept of pre-integrated volume rendering [MHC90, EKE01] and complements techniques like Incremental Subrange Integration, which allows interactive $O(n^2)$ lookup table generation [S1].

## Sources
[S1] High-Quality Lighting and Efficient Pre-Integration for Volume Rendering, https://www.cs.ucdavis.edu/~ma/papers/vissym04a.pdf, fetched 2026-10-29
