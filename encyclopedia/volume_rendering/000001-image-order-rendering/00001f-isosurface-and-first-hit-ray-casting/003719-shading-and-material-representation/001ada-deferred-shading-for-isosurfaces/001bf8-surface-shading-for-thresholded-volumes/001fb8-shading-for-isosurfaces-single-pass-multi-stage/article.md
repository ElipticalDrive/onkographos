# Shading for Isosurfaces (Single-Pass Multi-Stage)

Also called: Fast Rendering of Shaded Isosurfaces, Isosurface shading with register combiners, Shaded Iso-surfaces via Register Combiners

## Overview
This method is a single-pass rendering technique that exploits rasterization hardware to display shaded isosurfaces using a 3D gradient map and multi-stage rasterization, computing dot products and compositing in register combiners [S1, S2, unofficial][S3]. It eliminates the need for frame buffer copying required by earlier approaches, allowing for colored ambient and diffuse light sources [S3]. All shading computations are performed in the register combiners before fragments are combined, avoiding the copy operation to multiply pixel values with a color matrix [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset. Pre-computed voxel gradients and material properties [S2, unofficial].
*   **Output:** A shaded image of the isosurface(s).

**Data Structures:**
*   **Gradient Textures:** A set of 2D textures representing the volume slices [S1, unofficial]. The RGB components store the voxel gradient vector $\vec{n}$ [S1, unofficial]. The alpha component stores the material property [S1, S2, unofficial].
*   **Registers:** The graphics hardware's register combiner units, which support signed fixed-point values [S1, S2, unofficial].

**Parameters:**
*   **Light Vector ($\vec{l}$):** Stored in a constant color register [S1, S2, unofficial].
*   **Diffuse Color ($I_d$):** Stored in the primary color register [S1, S2, unofficial][S3].
*   **Ambient Color ($I_a$):** Stored in the secondary color register [S1, S2, unofficial][S3].
*   **Alpha Lookup Table:** Configured such that material ranges to be displayed have $\alpha > 0$, and others have $\alpha = 0$ [S1, S2, unofficial].

**Steps:**
1.  **Gradient and Material Encoding:** Compute the voxel gradient for the volume [S2, unofficial]. Write the gradient into the RGB components of a set of 2D textures representing the volume slices [S2, unofficial]. Code the material property in the alpha component of these textures [S1, S2, unofficial].
2.  **Interpolation (Stage 1):** Apply the first general combiner stage to interpolate intermediate slices [S2, unofficial]. This stage is identical to the setup described in [Surface shading for thresholded volumes](1159-surface-shading-for-thresholded-volumes.md) [S1, S2, unofficial]. The output is the interpolated gradient $\vec{n}$ [S1, S2, unofficial].
3.  **Dot Product Computation (Stage 2):** Use the second general combiner stage to compute the dot product between the interpolated gradient $\vec{n}$ and the light vector $\vec{l}$ [S3].
    *   Map variable $A$ to the RGB output of the first combiner stage (the interpolated gradient $\vec{n}$) [S1, S2, unofficial].
    *   Map variable $B$ to the second constant color register, which contains the light vector $\vec{l}$ [S1, S2, unofficial].
    *   Compute $A \cdot B$ (i.e., $\vec{n} \cdot \vec{l}$) in the RGB portion [S3].
    *   Do not modify the alpha component in this stage [S1, S2, unofficial].
    *   *Note:* The general combiner stages support signed fixed-point values, so there is no need to scale and bias vector components to the positive range [S1, S2, unofficial].
4.  **Compositing (Final Stage):** Use the final combiner stage to compute the lighting equation [S2, unofficial][S3]. The final combiner computes $AB + (1-A)C + D$ [S2, unofficial][S3].
    *   Assign variable $A$ to the primary color ($I_d$) [S1, S2, unofficial][S3].
    *   Map variable $B$ to the dot product computed by the RGB portion of the second general combiner ($\vec{n} \cdot \vec{l}$) [S1, S2, unofficial][S3].
    *   Set variable $C$ to zero [S1, S2, unofficial][S3].
    *   Map variable $D$ to the secondary color ($I_a$) [S1, S2, unofficial][S3].
    *   The resulting color is $I_d \cdot (\vec{n} \cdot \vec{l}) + I_a$ [S1, S2, unofficial][S3].
5.  **Transparency Handling (Optional):** To display multiple transparent isosurfaces:
    *   Set up the alpha lookup table so that material ranges to be displayed have $\alpha > 0$, and others have $\alpha = 0$ [S1, S2, unofficial].
    *   Disable the depth test [S1, S2, unofficial].
    *   Enable the alpha test to discard fragments with $\alpha = 0$ [S1, S2, unofficial].
    *   Enable alpha blending [S1, S2, unofficial].
    *   Render slices in back-to-front order to correctly accumulate semi-transparent isosurfaces [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for combiner inputs and operations
PRIMARY_COLOR = "primary_color_register"
SECONDARY_COLOR = "secondary_color_register"
CONSTANT_COLOR_REGISTER_2 = "constant_color_register_2"
ZERO = (0.0, 0.0, 0.0)
COMBINER_STAGE_1_OUTPUT_RGB = "stage1_output_rgb"
COMBINER_STAGE_2_OUTPUT_RGB = "stage2_output_rgb"
DOT_PRODUCT_RGB = "dot_product"
KEEP_ALPHA = "keep"
GREATER = "greater"

# Combiner stage configuration functions
def set_combiner_stage_2(input_a, input_b, operation, alpha_operation):
    """Configures the second general combiner stage."""
    # Maps input_a to variable A, input_b to variable B
    # Computes operation on RGB, applies alpha_operation to alpha
    pass

def set_combiner_final_stage(input_a, input_b, input_c, input_d, operation):
    """Configures the final combiner stage."""
    # Maps inputs to variables A, B, C, D
    # Computes operation: A * B + (1 - A) * C + D
    pass

# Rendering state functions
def enable_alpha_test():
    """Enables the alpha test in the graphics pipeline."""
    pass

def set_alpha_test_function(func, reference_value):
    """Sets the alpha test function and reference value."""
    pass

def disable_depth_test():
    """Disables the depth test in the graphics pipeline."""
    pass

def enable_alpha_blend():
    """Enables alpha blending in the graphics pipeline."""
    pass

def render_slices_back_to_front():
    """Renders the volume slices in back-to-front order."""
    pass

def setup_shaded_isosurface(volume_data, light_vector, diffuse_color, ambient_color):
    """
    Configures the hardware for single-pass shaded isosurface rendering.
    """
    
    # 1. Pre-compute gradients and encode into textures
    # For each slice z in volume:
    #   gradient_rgb = compute_gradient(volume[z])
    #   material_alpha = encode_material(volume[z])
    #   texture_2d[z].rgb = gradient_rgb
    #   texture_2d[z].a = material_alpha
    # Note: Hardware supports signed fixed-point, so no scaling/biasing needed.
    
    # 2. Configure Stage 1: Interpolation (Standard Multi-Texture Interpolation)
    # This stage interpolates the gradient from the 2D textures.
    # Let's assume this is handled by the parent method's setup.
    # Output of Stage 1: interpolated_gradient (RGB), alpha (unchanged)
    
    # 3. Configure Stage 2: Dot Product
    # Combines interpolated gradient (A) and light vector (B)
    set_combiner_stage_2(
        input_a=COMBINER_STAGE_1_OUTPUT_RGB, # Interpolated gradient n
        input_b=CONSTANT_COLOR_REGISTER_2,   # Light vector l
        operation=DOT_PRODUCT_RGB,           # Computes n . l
        alpha_operation=KEEP_ALPHA           # Alpha is not modified
    )
    
    # 4. Configure Final Stage: Compositing
    # Formula: A * B + (1 - A) * C + D
    # We want: Id * (n . l) + Ia
    # So: A = Id, B = (n . l), C = 0, D = Ia
    set_combiner_final_stage(
        input_a=PRIMARY_COLOR,               # Diffuse color Id
        input_b=COMBINER_STAGE_2_OUTPUT_RGB, # Dot product (n . l)
        input_c=ZERO,                        # Set to zero
        input_d=SECONDARY_COLOR,             # Ambient color Ia
        operation="COMBINE_RGB"              # Computes A*B + (1-A)*C + D
    )
    
    # 5. Setup Transparency State (if needed)
    enable_alpha_test()
    set_alpha_test_function(GREATER, 0)   # Discard alpha == 0
    disable_depth_test()
    enable_alpha_blend()
    
    # 6. Render
    render_slices_back_to_front()
```

**Edge Cases and Pitfalls:**
*   **Limited Registers:** It is not possible to write initial values to the two spare registers displayed in Fig. 2 of [S3], limiting the ability to add a second diffuse light source without sacrificing trilinear interpolation or separate ambient/diffuse colors [S3].
*   **Signed Fixed-Point:** The method relies on the hardware's support for signed fixed-point values in general combiner stages. If the hardware does not support this, scaling and biasing to the positive range would be required [S1, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Single-pass rendering [S1, unofficial].
*   **Memory Complexity:** Requires 2D textures for each slice storing gradient (RGB) and material (A) [S1, S2, unofficial].
*   **Strengths:** Avoids frame buffer copy operations required by color matrix multiplication [S1, unofficial]. Allows colored ambient and diffuse light sources [S3]. Efficiently adapted to GeForce graphics processors [S1, S2, unofficial].
*   **Limitations:** Limited by the number of available input registers in the register combiner, restricting the number of light sources or additional shading terms [S3]. Requires hardware support for register combiners and signed fixed-point values [S1, S2, unofficial].
*   **When to Use:** When real-time shaded isosurface rendering is required on hardware supporting register combiners, and frame buffer copies are a bottleneck [S2, unofficial].
*   **When Not to Use:** When multiple diffuse light sources are needed beyond the single source supported by the register constraints, or on hardware lacking register combiner support [S3].

## Background
This method was introduced by Westermann and Ertl [S1, S2, unofficial]. It exploits rasterization hardware to display shaded isosurfaces using a 3D gradient map [S1, S2, unofficial]. The technique was efficiently adapted to the GeForce graphics processor [S1, S2, unofficial]. It is a single-pass rendering technique, distinguishing it from earlier methods that required copying the frame buffer to multiply pixel values with a color matrix [S1, unofficial][S3].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S3] Interactive Volume Rendering on Standard PC Graphics ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28
