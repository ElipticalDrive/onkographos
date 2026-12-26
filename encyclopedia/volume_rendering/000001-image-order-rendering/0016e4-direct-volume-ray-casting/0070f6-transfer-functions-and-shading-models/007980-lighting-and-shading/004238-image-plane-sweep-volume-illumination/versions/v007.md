# Image Plane Sweep Volume Illumination

Also called: Image Plane Sweep, Sundén et al

## Overview
Image Plane Sweep Volume Illumination is a GPU-based volume ray-casting technique that reduces illumination computation complexity by exploiting the plane sweep paradigm [S1]. It enables interactive frame rates for advanced effects such as scattering and shadowing by computing illumination in image space along projected light directions before casting viewing rays [S1][S2, unofficial]. It differs from standard ray casting by processing screen-space lines sequentially rather than casting rays directly from the viewpoint [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scalar volume field $V$, light direction $\mathbf{l}$, view direction $\mathbf{v}$, transfer function parameters, and optical model parameters [S1][S2, unofficial].
*   **Outputs:** Shaded color image [G].

**Data Structures:**
*   **Illumination Cache:** A 1D buffer or texture storing precomputed illumination values for each pixel column in the image space [G]. The size corresponds to the image resolution along the sweep direction [G].
*   **Volume Grid:** Standard 3D texture or grid representation of $V(\mathbf{p})$ [G].

**Steps:**
1.  **Project Light Direction:** Project the light direction vector $\mathbf{l}$ onto the image plane to determine the sweep direction [S2, unofficial].
2.  **Line-Sweep Illumination Computation:** Perform a line-sweep computation in image space along the projected direction to calculate illumination information [S2, unofficial]. This step reformulates the optical model to support single scattering with a single light direction or multiple scattering resulting from high albedo [S1].
3.  **Combine Scattering Models:** To achieve high-frequency shadowing and diffuse scattering effects simultaneously, combine the single-scattering and multiple-scattering formulations [S1].
4.  **Ray Casting with Precomputed Lighting:** Cast viewing rays from the image plane line by line [S2, unofficial]. For each sample point along the ray, modify the shading using the precomputed line lighting information [S2, unofficial].
5.  **Compositing:** Accumulate the shaded samples using the front-to-back alpha compositing equation defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G].

**Formulas:**
The exact illumination cache update and optical model formulas are not provided in the sources [S1]. The shading modification applies the precomputed illumination value $L_{\text{pre}}$ to the base transfer function color $\mathbf{c}_{\text{base}}$:
$$ \mathbf{c}_{\text{shaded}} = \mathbf{c}_{\text{base}} \cdot L_{\text{pre}} $$

**Parameters:**
*   **Optical Model Formulation:** Selects between single scattering with a single light direction or multiple scattering for high albedo scenarios [S1].
*   **Scattering Coefficients:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Light Direction Alignment:** If the light direction is parallel to the image plane, the sweep direction may become degenerate [G].
*   **Precision:** Standard floating-point precision applies to ray casting and compositing [G].
*   **Boundary Conditions:** Not given in the sources [S1].

## Subtopics

## Operating characteristics
*   **Time Complexity:** Reduced illumination computation complexity compared to standard ray casting, enabling interactive frame rates [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Supports interactive scattering and shadowing; combines high-frequency shadows with diffuse scattering [S1].
*   **Limitations:** Limited to specific optical models (single or multiple scattering); dependent on light direction projection [S1][S2, unofficial].
*   **When to Use:** Interactive volume rendering requiring shadowing and scattering effects [S1].
*   **When Not to Use:** Not given in the sources [S1].

## Background
Originated by Sundén et al. [101] (cited as [SYR11] in [S1] and [101] in [S2, unofficial]) [S1][S2, unofficial]. It is based on a GPU-based volume ray-casting technique [S1]. The method was developed to allow the integration of advanced illumination effects into interactive volume rendering [S1].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
