# Reflected Light Component Lookup

Also called: Gradient-based shading lookup, Gradient-material lookup table, Lookup Table Shading, Lookup Table for Shading, Material-Gradient Lookup Table, Precomputed shading table, Reflected Light Lookup Table, Shading via lookup tables

## Overview
Reflected Light Component Lookup is a shading method that pre-calculates surface responses (diffuse and specular) for combinations of quantized gradient directions and material types, storing them in a lookup table to enable efficient rendering of directional lighting in volume data [S1, S2, unofficial][S3]. It departs from earlier 3D texture map methods by supporting directional lighting effects, which necessitates table recalculation upon volume rotation or light movement [S1, S2, unofficial][S3][S5, unofficial]. It builds on [Gradient-Based Boundary Classification](2571-gradient-based-boundary-classification.md) by using the classification result (material index) and gradient magnitude to determine shading parameters [G].

## How it works
**Inputs:**
*   Volume data field values [S1, S2, unofficial][S3][S5, unofficial].
*   Classification parameters defining material indices $M$ and reflection properties [G].
*   Number of materials $m$ specified by the client [S1, S2, unofficial][S3][S5, unofficial].
*   Number of refinement levels $k$ for gradient quantization [S1, S2, unofficial][S3][S5, unofficial].
*   Lighting parameters (color, direction) and shading model settings [S4].

**Outputs:**
*   A 3D texture map (lookup table) containing pre-computed color intensities for each voxel, indexed by material and gradient [S1, unofficial].
*   Rendered image with directional lighting effects [S1, unofficial].

**Data Structures:**
1.  **Lookup Table (Texture Map):**
    *   Layout: Array of size $(m + 1) \times g$ entries [S1, S2, unofficial][S3][S5, unofficial].
    *   Entry format: Packed integer representation of floating-point color values in range $[0, 1.0]$, stored in 32-bit or 64-bit texture-map entries [S1, S2, unofficial][S3][S5, unofficial].
    *   Indexing:
        *   For voxels with reflection properties: Index $= M \cdot g + G$ [S1, S2, unofficial][S3][S5, unofficial].
        *   For voxels without reflection properties: Index $= M$ [S1, S2, unofficial][S3][S5, unofficial].
    *   Material 0 is the null material; its entries store colors for ambient materials, which do not require a gradient index [S1, S2, unofficial][S3][S5, unofficial].

2.  **Voxel Fields (for implementation context, e.g., VolPack):**
    *   Color field: Contains encoded surface normal index (derived from gradient) [S4].
    *   Weight field: Contains material weights for multi-material voxels [S4].

**Parameters:**
*   $m$: Number of materials [S1, S2, unofficial][S3][S5, unofficial].
*   $k$: Number of refinement levels for quantized gradients [S1, S2, unofficial][S3][S5, unofficial].
*   $g$: Number of quantized gradients, calculated as $g = 30 \cdot 4^k + 2$ [S1, S2, unofficial][S3][S5, unofficial].
*   $M$: Material index for a voxel [S1, S2, unofficial][S3][S5, unofficial].
*   $G$: Quantized gradient index for a voxel [S1, S2, unofficial][S3][S5, unofficial].

**Steps:**

1.  **Gradient Quantization Setup:**
    *   Quantize the gradient direction space into a finite number of unit gradients by tessellating a unit sphere into triangles and using the vertices as quantized gradient directions [S1, S2, unofficial][S3][S5, unofficial].
    *   Calculate the number of quantized gradients $g$ using the formula:
        $$g = 30 \cdot 4^k + 2$$
        where $k$ is the number of refinement levels [S1, S2, unofficial][S3][S5, unofficial].

2.  **Lookup Table Initialization:**
    *   Allocate a lookup table with $(m + 1) \times g$ entries [S1, S2, unofficial][S3][S5, unofficial].
    *   Initialize the table based on lighting and shading parameters [S4].
    *   For each material $i$ from $0$ to $m$:
        *   If $i = 0$ (ambient/null material):
            *   For each gradient index $j$ from $0$ to $g-1$:
                *   Calculate ambient color intensity for material 0 [S5, unofficial].
                *   Store in table entry $(0, j)$ [S1, S2, unofficial][S3][S5, unofficial].
        *   If $i > 0$ (reflecting material):
            *   For each gradient index $j$ from $0$ to $g-1$:
                *   Determine the quantized gradient index $G$ corresponding to the closest available quantized gradient [S1, S2, unofficial][S3][S5, unofficial].
                *   Calculate the surface response using the "half-way vector" specularity model and Lambertian diffuse shading [S1, S2, unofficial][S3][S5, unofficial].
                *   Add the ambient component to the reflected light component [S1, S2, unofficial][S3][S5, unofficial].
                *   Clamp the resulting color intensities to the range $[0, 1.0]$ [S1, S2, unofficial][S3][S5, unofficial].
                *   Convert floating-point values to integers in an appropriate range [S1, S2, unofficial][S3][S5, unofficial].
                *   Pack the integer values into a 32-bit or 64-bit texture-map entry [S1, S2, unofficial][S3][S5, unofficial].
                *   Store the entry in the lookup table at index $(i \cdot g + j)$ [S1, S2, unofficial][S3][S5, unofficial].

3.  **Voxel Processing (Setup Procedure):**
    *   For each voxel in the volume:
        *   Classify the voxel's material index $M$ based on the data value and classification parameters [S1, S2, unofficial][S3][S5, unofficial].
        *   Calculate the voxel's field gradient vector $\vec{\nabla}$ [S1, S2, unofficial][S3][S5, unofficial].
        *   Determine if the voxel has reflection properties based on criteria from [Gradient-Based Boundary Classification](2571-gradient-based-boundary-classification.md) [S1, S2, unofficial][S3][S5, unofficial].
        *   If the voxel has reflection properties:
            *   Find the closest available quantized gradient index $G$ from the pre-computed set [S1, S2, unofficial][S3][S5, unofficial].
            *   Calculate the final lookup index: $Index = M \cdot g + G$ [S1, S2, unofficial][S3][S5, unofficial].
        *   If the voxel has no reflection properties:
            *   Calculate the final lookup index: $Index = M$ [S1, S2, unofficial][S3][S5, unofficial].
        *   Store the encoded surface normal index and material weight index in the voxel fields for rendering [S4].

4.  **Rendering:**
    *   For each voxel during rendering:
        *   Retrieve the pre-computed color from the lookup table using the computed lookup index [S1, S2, unofficial][S3][S5, unofficial].
        *   Use the color for compositing [S1, S2, unofficial][S3][S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
# m: number of materials
# k: number of refinement levels for gradient quantization
# g: number of quantized gradients = 30 * 4^k + 2
# M: material index for a voxel
# G: quantized gradient index for a voxel

# Pre-computation Phase
def initialize_lookup_table(m, k, lighting_params):
    g = 30 * (4 ** k) + 2
    lookup_table = [None] * ((m + 1) * g)
    quantized_gradients = tessellate_sphere(g) # Returns g unit vectors [G]
    for mat_idx in range(m + 1):
        for grad_idx in range(g):
            if mat_idx == 0:
                color = calculate_ambient_color(mat_idx, lighting_params)
            else:
                grad_vec = quantized_gradients[grad_idx]
                color = calculate_reflected_light(mat_idx, grad_vec, lighting_params)
                color = color + calculate_ambient_color(mat_idx, lighting_params)
            color = clamp(color, 0.0, 1.0)
            packed = pack_color_to_texture_entry(color)
            lookup_table[mat_idx * g + grad_idx] = packed
    return lookup_table, g

def compute_voxel_lookup_index(voxel_data, classification_params, g):
    M = classify_material(voxel_data, classification_params)
    grad_vec = calculate_gradient(voxel_data)
    has_reflection = check_reflection_properties(voxel_data, classification_params)
    if has_reflection:
        grad_idx = find_closest_quantized_gradient(grad_vec)
        G = grad_idx
        return M * g + G
    else:
        return M

def render_voxel(lookup_index, lookup_table):
    packed = lookup_table[lookup_index]
    return unpack_color_from_texture_entry(packed)

# Helper definitions (standard operations) [G]
def tessellate_sphere(num_vectors):
    # Standard sphere tessellation returning unit vectors
    return [None] * num_vectors

def classify_material(data, params):
    # Returns material index based on field value and thresholds
    return 0

def calculate_gradient(data):
    # Returns gradient vector via finite differences
    return [0.0, 0.0, 0.0]

def check_reflection_properties(data, params):
    # Returns boolean based on gradient magnitude and classification criteria
    return True

def find_closest_quantized_gradient(grad_vec):
    # Returns index of vector with maximum dot product
    return 0

def calculate_ambient_color(mat_idx, lighting):
    # Returns ambient color component
    return [0.0, 0.0, 0.0]

def calculate_reflected_light(mat_idx, grad_vec, lighting):
    # Computes half-way vector specularity + Lambertian diffuse
    return [0.0, 0.0, 0.0]

def clamp(color, min_val, max_val):
    return [max(min_val, min(max_val, c)) for c in color]

def pack_color_to_texture_entry(color):
    # Converts [0,1] floats to packed 32/64-bit integer
    return 0

def unpack_color_from_texture_entry(packed):
    # Converts packed integer back to [0,1] floats
    return [0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
*   **Lighting Changes:** The lookup table must be recalculated whenever lighting factors change, including volume rotation or light source movement [S1, S2, unofficial][S3][S5, unofficial]. This is a significant computational overhead compared to methods without directional lighting [S1, S2, unofficial][S3][S5, unofficial].
*   **Gradient Quantization Error:** The accuracy of the shading depends on the density of quantized gradients [G]. A low $k$ results in coarse shading artifacts [G].
*   **Material 0 Handling:** Material 0 is the null material, but its entries are used for ambient materials [S1, S2, unofficial][S3][S5, unofficial]. Care must be taken to ensure the correct index is used for non-reflecting voxels [S1, S2, unofficial][S3][S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Pre-computation is $O(m \cdot g)$, where $m$ is the number of materials and $g$ is the number of quantized gradients [G]. Rendering is $O(1)$ per voxel for lookup [G]. However, recalculation is required for any lighting change [S1, S2, unofficial][S3][S5, unofficial].
*   **Memory Complexity:** The lookup table size is $(m + 1) \cdot g$ entries [S1, S2, unofficial][S3][S5, unofficial]. Each entry is 32 or 64 bits [S1, S2, unofficial][S3][S5, unofficial].
*   **Strengths:** Enables efficient directional lighting in volume rendering [S1, S2, unofficial][S3]. Supports multiple materials with different shading parameters [S1, S2, unofficial][S3, S4][S5, unofficial].
*   **Limitations:** Requires recalculation of the lookup table for any change in lighting or volume orientation, which can be costly for interactive applications [S1, S2, unofficial][S3][S5, unofficial].
*   **When to use:** When directional lighting effects are desired and the volume/lighting configuration is static or changes infrequently [S1, S2, unofficial][S3][S5, unofficial].
*   **When not to use:** When interactive rotation or dynamic lighting is required, as the recalculation overhead may be prohibitive [S1, S2, unofficial][S3][S5, unofficial].

## Background
The method was introduced by Van Gelder and Kim in 1996 in "Direct Volume Rendering with Shading via Three-Dimensional Textures" [S1, S2, unofficial][S3][S5, unofficial]. It was implemented in the VolPack library [S4]. It departs from earlier work [Lev90a, LL94] by interpreting gradient magnitude in the context of data value and classification parameters, rather than in isolation [S1, S2, unofficial][S3][S5, unofficial]. It also extends previous 3D texture map methods [CN93, CCF94, WVGW94] by supporting directional lighting, which necessitates the lookup table recalculation [S1, S2, unofficial][S3][S5, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19970021689: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970021689, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S3] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S4] VolPack User's Guide, http://www-graphics.stanford.edu/software/volpack/vp_userguide.html, fetched 2026-10-28
[S5] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
