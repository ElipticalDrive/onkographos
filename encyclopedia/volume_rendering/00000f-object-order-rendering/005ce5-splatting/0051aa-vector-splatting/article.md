# Vector Splatting

Also called: Anisotropic Splatting, Anisotropic Texture Splats, Combined Vector and Scalar Texture Splats, Texture Mapped Vector Splat, Textured Splats, Vector Field Splatting, Vector Splats

## Overview
Vector Splatting is a technique for visualizing vector fields by embedding directional indicators into scalar reconstruction texture maps, allowing the simultaneous rendering of scalar density and vector direction [S1, unofficial]. It generalizes scalar splatting by rendering small texture-mapped squares perpendicular to the viewing direction, where the texture indicates velocity direction and magnitude [S2, unofficial]. Unlike standard scalar splatting which only conveys intensity, Vector Splatting encodes flow direction through the rotation of anisotropic streaks and magnitude through color or foreshortening [S1, unofficial]. It builds on [Splatting](23-splatting.md) by adding geometric transformation and texture mapping logic to represent 3D vector data [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D vector field $\mathbf{V}(x,y,z)$ and optionally a scalar field $\rho(x,y,z)$, along with viewing and projection matrices [S1, unofficial].
*   **Output:** A 2D image where pixels contain color and opacity derived from both scalar density and vector direction/magnitude [S1, unofficial].

**Data Structures:**
1.  **Vector Texture Map:** A 2D texture array used to encode vector direction and magnitude cues [S1, unofficial].
    *   **Structure:** The texture is organized into rows and columns [S1, unofficial].
        *   **Rows:** Represent temporal phases for animation (e.g., 16 maps in a cycle) [S1, unofficial]. Each row contains "streaks" resembling motion-blurred particles that grow brighter in the direction of motion (towards the right) [S2, unofficial].
        *   **Columns:** Represent foreshortening levels based on the viewing direction component $V_z$ [S1, unofficial].
    *   **Components:** The texture is typically two-component:
        *   **Intensity Map:** Provides the scalar intensity value $I_s$ [S1, unofficial].
        *   **Opacity/Indicator Map:** Provides the vector indicator opacity $I_v$ [S1, unofficial].
2.  **Splat Primitive:** A square polygon defined in local space, rendered perpendicular to the viewing direction [S2, unofficial].

**Algorithm Steps:**

1.  **Pre-compute View Inverse:** Compute the inverse of the viewing matrix $\mathbf{M}_{view}^{-1}$ once for the entire dataset to transform vectors from world space to viewing space [S1, unofficial].

2.  **Iterate Primitives:** For each voxel or particle $k$ in the volume:
    a.  **Transform Vector:** Retrieve the vector $\mathbf{v}_k = (v_x, v_y, v_z)$ at the voxel position. Transform it to viewing coordinates using $\mathbf{M}_{view}^{-1}$ [S1, unofficial].
    b.  **Determine Rotation:** Project the vector to the screen plane $(v_x, v_y)$ to determine the rotation angle $\theta$ of the polygon splat [S1, unofficial]. Orient the square so that the texture streaks point in this projected direction [S2, unofficial].
    c.  **Determine Foreshortening/Indexing:**
        *   Use $v_z$ to index into the column of the texture map corresponding to the appropriate foreshortening level [S1, unofficial].
        *   *Alternative for Animation:* Assign each splat a random index into the rows of the texture map. For animation, add a changing phase shift to this index over time [S1, unofficial].
    d.  **Transform Position:** Transform the voxel position to screen space using the viewing and projection matrices [S2, unofficial].

3.  **Rasterization and Compositing:**
    a.  **Render Splat:** Render the oriented square polygon at the projected position [S2, unofficial].
    b.  **Texture Mapping:** Map the texture coordinates such that the specific row (phase) and column (foreshortening) are sampled [S1, unofficial].
    c.  **Color/Opacity Blending:** Combine the polygon's vertex color/opacity with the texture map's color/opacity using hardware arithmetic [S2, unofficial].
        *   Let $I_s$ be the intensity value from the scalar texture map.
        *   Let $I_v$ be the opacity/vector indicator value from the vector texture map.
        *   Let $(R_c, G_c, B_c)$ be the color components of the vector (modifiable per splat for magnitude coding) [S1, unofficial].
        *   Let $A_s$ be the polygon opacity (scalar field opacity) [S1, unofficial].
        *   The resulting color $(R, G, B)$ and opacity $A$ are computed as [S1, unofficial]:
            $$ R = I_s \cdot (1 - I_v) + R_c \cdot I_v $$
            $$ G = I_s \cdot (1 - I_v) + G_c \cdot I_v $$
            $$ B = I_s \cdot (1 - I_v) + B_c \cdot I_v $$
            $$ A = A_s \cdot I_v $$
    d.  **Accumulate:** Add the result to the frame buffer using alpha blending [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Foreshortening Artifacts:** Simply shortening the polygon in the vector direction to indicate depth leads to noticeable thin splats or regions of no activity [S1, unofficial].
*   **Texture Windowing:** Changing texture mapping coordinates in the x-axis direction to simulate foreshortening cannot be automatically windowed by current hardware, leading to artifacts [S1, unofficial]. Using a pre-computed table of textures indexed by $V_z$ avoids this [S1, unofficial].
*   **Performance:** Vector splats incur approximately a 50% performance penalty compared to scalar-only splats due to the matrix multiplication required for each vector to transform it to screen space [S1, unofficial].

## Subtopics

### Doppler Speckles
A vectorial visualization method introduced by Benger et al. (2009) used to show the movement of gas, specifically to analyze angular momentum conservation and differential movement in stripped gas tails [S3, book]. It extends anisotropic splatting by adding colorization mimicking Doppler shift, where the velocity component in the view direction is mapped to red or blue [S3, book]. It is particularly effective for astrophysical data and can display tangential vectors or acceleration of galaxy trajectories [S3, book].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of splats/voxels [S1, unofficial]. Each splat requires a matrix-vector multiplication for direction and position transformation [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing voxel data plus $O(T)$ for the texture map cycle (where $T$ is the number of texture frames, e.g., 16) [S1, unofficial].
*   **Performance:** Vector splats incur approximately a 50% performance penalty in matrix multiplication compared to scalar-only splats [S1, unofficial]. However, for many small scalar texture splats, the algorithm can be faster than Gaussian splats due to the trade-off of rendering one textured splat versus computing Gaussian weights [S1, unofficial].
*   **Strengths:** Allows simultaneous visualization of scalar density and vector direction; supports real-time animation of flow fields using texture cycles [S2, unofficial].
*   **Limitations:** The 50% performance overhead from vector transformation [S1, unofficial]; artifacts from naive foreshortening techniques [S1, unofficial].
*   **When to use:** When visualizing 3D vector fields (e.g., wind, fluid flow, galaxy trajectories) where both magnitude (via scalar density or color) and direction (via anisotropic streaks) are critical [S1, unofficial][S3, book].
*   **When not to use:** When rendering high-order tensor fields (requires different methods) or when extreme performance is required and vector direction is not essential [G].

## Background
Vector Splatting was introduced by Crawfis and Max (1993) as an extension of scalar texture splatting to visualize vector fields [S2, unofficial]. It was implemented in the SGI Explorer system using the Inventor graphics library, utilizing C++ subclasses for textured splats [S1, unofficial]. The technique uses anisotropic textures with streaks resembling motion-blurred particles to indicate velocity direction [S2, unofficial]. It has been applied to climate data (wind over North America) and astrophysical simulations (gas dynamics in galaxy clusters) [S1, unofficial][S3, book].

## Sources
[S1] Texture splats for 3D vector and scalar field visualization, https://digital.library.unt.edu/ark:/67531/metadc1339952/, fetched 2026-10-26 (unofficial)
[S2] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
[S3] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
