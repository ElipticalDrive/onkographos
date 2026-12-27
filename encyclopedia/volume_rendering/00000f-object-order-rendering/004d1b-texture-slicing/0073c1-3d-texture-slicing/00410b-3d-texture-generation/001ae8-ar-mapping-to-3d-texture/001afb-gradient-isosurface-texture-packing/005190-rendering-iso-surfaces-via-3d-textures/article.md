# Rendering Iso-surfaces via 3D Textures

Also called: Gradient Shading for Iso-surfaces, Matrix-based gradient shading, Non-polygonal 3D texture based iso-surface rendering, Per-pixel iso-surface rendering

## Overview
This method builds on [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md) to render shaded iso-surfaces on a per-pixel basis using hardware-accelerated 3D texture mapping and OpenGL alpha testing, completely avoiding polygonal reconstruction [S1, S2, unofficial]. It differs from polygonal approaches (e.g., Marching Cubes) by eliminating the enormous triangle count and surface-fitting effort, and from pre-computed lighting textures by allowing dynamic lighting changes without reloading texture memory [S1, unofficial]. The method is conceptually similar to traditional volume ray-casting for iso-surfaces but replaces per-ray volumetric integration with an alpha test to capture the first surface hit along each view ray [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D scalar volume dataset $V$ of size $W \times H \times D$ [S1, S2, unofficial].
- Input: Iso-value threshold $T$ [S1, S2, unofficial].
- Input: Light direction vector $L$ (normalized) [S1, S2, unofficial].
- Input: Model rotation matrix $M_{rot}$ [S1, S2, unofficial].
- Input: Material parameters: diffuse reflectivity $k_d$, ambient intensity $I_a$ [S1, S2, unofficial].
- Output: 2D image of the shaded iso-surface [S1, S2, unofficial].

**Data Structures:**
1. **Gradient-Isosurface Texture:** A 4-component 3D texture $T_{tex}$ with dimensions $W \times H \times D$ [S1, S2, unofficial].
   - **RGB Channels:** Store the material gradient $\nabla V$ at each voxel, scaled and biased to the $[0, 1]$ range [S1, S2, unofficial].
   - **Alpha Channel:** Store the material value $V(x,y,z)$ at each voxel [S1, S2, unofficial].
2. **Color Matrix:** A 4x4 matrix $CM$ used for pixel transfer operations [S1, S2, unofficial].

**Preprocessing (Texture Generation):**
1. Compute the gradient $\nabla V_i = (\frac{\partial V}{\partial x}, \frac{\partial V}{\partial y}, \frac{\partial V}{\partial z})_i$ for each voxel $i$ [G].
2. Scale and translate gradient components by a factor of 0.5 and bias by -1 to clamp them to $[0, 1]$:
   $$ G_{rgb} = 0.5 \cdot \nabla V + 0.5 $$
   [S1, S2, unofficial]
3. Assign the material value $V_i$ to the alpha component:
   $$ A = V_i $$
   [S1, S2, unofficial]
4. Populate $T_{tex}$ with $(G_{rgb}, A)$ [S1, S2, unofficial].

**Rendering Steps:**
1. **Setup:** Enable 3D texture mapping and OpenGL alpha testing [S1, S2, unofficial]. Set the alpha test reference value to the iso-value $T$ [S1, S2, unofficial].
2. **Surface Selection Pass:** Perform texture-mapped volume rendering (slicing) of $T_{tex}$ [S1, S2, unofficial].
   - The alpha test rejects pixels where the alpha component (material value) is less than $T$ [S1, S2, unofficial].
   - Only pixels passing the depth test and having $\alpha \ge T$ are drawn [S1, S2, unofficial].
   - This effectively selects the first surface point along each view ray [S1, S2, unofficial].
   - The frame buffer now contains the scaled gradients in RGB and the material value in Alpha at surface points [S1, S2, unofficial].
3. **Shading Pass:** Apply shading to the frame buffer contents using one of two methods:

   **Method A: Gradient Shading (Matrix-based)** [S1, S2, unofficial]
   1. Initialize the Color Matrix $CM$. The sources disagree on the scaling/bias matrix: [S2, unofficial] provides a diagonal scaling matrix for independent channel operations, while [S1, unofficial] provides a lower-triangular variant [S1, S2, unofficial].
      $$ CM = \begin{pmatrix} L_x & L_y & L_z & 0 \\ L_x & L_y & L_z & 0 \\ L_x & L_y & L_z & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix} M_{rot} \begin{pmatrix} 2 & 0 & 0 & -1 \\ 0 & 2 & 0 & -1 \\ 0 & 0 & 2 & -1 \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
      [S2, unofficial]
      *Note: [S1, unofficial] defines the scaling matrix as $\begin{pmatrix} 2 & 0 & 0 & -1 \\ 2 & 2 & 0 & -1 \\ 0 & 0 & 2 & -1 \\ 0 & 0 & 0 & 1 \end{pmatrix}$ [S1, unofficial].*
   2. Transform normal vectors by $M_{rot}$ to account for object orientation [S1, S2, unofficial].
   3. Scale and translate pixel values back to range $[-1, 1]$ for proper surface shading (inverse of the storage bias) [S1, S2, unofficial].
   4. Copy the frame buffer contents onto itself [S1, S2, unofficial]. During this copy, each pixel is post-multiplied by $CM$ [S1, S2, unofficial].
   5. Add ambient term and scale by diffuse reflectivity [S1, S2, unofficial]. The resulting pixel color $C$ is:
      $$ \begin{bmatrix} I_a \\ I_a \\ I_a \\ 0 \end{bmatrix} + \begin{bmatrix} k_d \\ k_d \\ k_d \\ 1 \end{bmatrix} \left( CM \begin{bmatrix} R \\ G \\ B \\ \alpha \end{bmatrix} \right) = \begin{bmatrix} k_d \langle L, N_{rot} \rangle + I_a \\ k_d \langle L, N_{rot} \rangle + I_a \\ k_d \langle L, N_{rot} \rangle + I_a \\ \alpha \end{bmatrix} $$
      [S1, S2, unofficial]
      Where $N_{rot}$ is the rotated normal derived from the gradient [S1, S2, unofficial].

   **Method B: Gradientless Shading (Forward Differences)** [S1, unofficial]
   1. Render the material values for the original surface points using the alpha test [S1, unofficial].
   2. Render the material values for surface points shifted towards the light source direction $L$ by re-sampling with offset coordinates [S1, unofficial].
   3. Use OpenGL blending to compute the forward difference between these two passes:
      $$ I_d \approx \frac{\partial X}{\partial L} = X(\vec{p}_0) - X(\vec{p}_0 + \Delta \cdot \vec{L}) $$
      [S1, unofficial]
   4. Combine with ambient term [S1, unofficial].

**Pseudocode (Gradient Shading Method):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_iso_surface(volume, iso_value, light_dir, model_rot, k_d, I_a):
    W, H, D = volume.shape
    tex = [[[[0.0, 0.0, 0.0, 0.0] for _ in range(D)] for _ in range(H)] for _ in range(W)]
    
    # Preprocessing
    for x in range(W):
        for y in range(H):
            for z in range(D):
                grad = compute_gradient(volume, x, y, z)  # [G]
                tex[x][y][z][:3] = [0.5 * g + 0.5 for g in grad]
                tex[x][y][z][3] = volume[x][y][z]
    
    # Setup OpenGL state
    enable_3d_texture_mapping(tex)
    enable_alpha_test()
    set_alpha_reference(iso_value)
    
    # Surface Selection Pass
    draw_volume_slice(tex)  # Alpha test rejects alpha < iso_value
    
    # Shading Pass: Copy frame buffer to itself with Color Matrix
    L = light_dir
    M_rot = model_rot
    scale_bias = [[2, 0, 0, -1], [0, 2, 0, -1], [0, 0, 2, -1], [0, 0, 0, 1]]
    light_mat = [[L[0], L[1], L[2], 0], [L[0], L[1], L[2], 0], [L[0], L[1], L[2], 0], [0, 0, 0, 1]]
    
    # Matrix multiplication: CM = light_mat @ M_rot @ scale_bias
    CM = mat_mul(mat_mul(light_mat, M_rot), scale_bias)
    
    # Apply CM via framebuffer copy
    apply_color_matrix(CM)
    copy_framebuffer_to_self()
    
    # Add ambient term and scale by diffuse reflectivity
    ambient_vec = [I_a, I_a, I_a, 0]
    scale_vec = [k_d, k_d, k_d, 1]
    final_pixels = []
    for pixel in frame_buffer_pixels:
        result = mat_vec_mul(CM, pixel)
        final = [ambient_vec[i] + scale_vec[i] * result[i] for i in range(4)]
        final_pixels.append(final)
    return final_pixels
```

**Parameters:**
- $\Delta$: Step size for forward differences in gradientless shading. Not given in the sources [S1, unofficial].
- $k_d$: Diffuse reflectivity [S1, S2, unofficial].
- $I_a$: Ambient intensity [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Limited frame buffer precision may result in slightly less contrast and a brighter appearance compared to software ray-casting [S1, unofficial].
- **Interpolation:** Hardware texture interpolation is used to re-sample data, which may introduce smoothing artifacts [S2, unofficial].
- **Lighting Model:** Assumes a parallel light source at infinity [S1, S2, unofficial].

## Operating characteristics
- **Time Complexity:** Hardware-accelerated per-pixel operations [S1, unofficial]. The method achieved about 6 frames per second for realistically sized data sets, compared to roughly 9 seconds for a software-based ray-caster rendering the same surface [S1, unofficial].
- **Memory Complexity:** Requires storing a 4-component 3D texture (RGB for gradient, Alpha for value), which uses more memory than a single-component scalar texture but avoids polygonal mesh storage [S1, unofficial].
- **Strengths:** Avoids polygonal reconstruction overhead; allows interactive manipulation of isovalue; dynamic lighting changes do not require texture reloading [S1, unofficial].
- **Limitations:** Limited by frame buffer precision; hardware interpolation artifacts; assumes parallel lighting [S1, S2, unofficial].
- **When to use:** Interactive visualization of iso-surfaces where lighting changes frequently and polygonal generation is too slow [S1, unofficial].
- **When not to use:** When high-precision shading is required, or when complex lighting models (e.g., multiple lights, shadows) are needed [S1, S2, unofficial].

## Background
Originated in the late 1990s/early 2000s as a method to combine hardware-accelerated volume rendering with shading [S1, S2, unofficial]. It was designed to overcome the limitations of polygonal approaches (like Marching Cubes) which produced enormous triangle counts and were unsuitable for interactive isovalue manipulation [S1, S2, unofficial]. It also improved upon pre-computed lighting textures by allowing dynamic lighting updates without reloading texture memory [S1, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
