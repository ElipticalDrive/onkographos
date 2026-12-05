# Separate Color and Intensity Transfer Functions

Also called: L*a*b* color space transfer function

## Overview
This method decouples color and intensity mapping in volume rendering by using a color space that separates luminance from chromaticity [S1]. It allows independent transfer functions for brightness and color, addressing the entanglement of these attributes in RGB-based approaches [S1].

## How it works
**Inputs:** Not given in the sources [S1, S2].
**Outputs:** Not given in the sources [S1, S2].
**Data Structures:**
*   **L*a*b* Coordinates:** A 3D representation consisting of $L^*$ (lightness, 0–100), $a^*$ (red-green axis), and $b^*$ (yellow-blue axis) [S2]. It can also use cylindrical coordinates $L^*C^*h^\circ$, where $C^*$ is chroma and $h^\circ$ is hue angle [S2].
*   **Transfer Functions:** $T_L$ for luminance, and user-defined $T_a$, $T_b$ for chrominance [S1].
**Steps:**
1. **Represent data in L*a*b* space:** Use a color space that separates intensity from chromaticity, such as L*a*b* [S1].
2. **Compute luminance transfer function ($T_L$):** Apply the algorithm introduced for the monochromatic case (JND mapping) to compute the luminance transfer function [S1].
3. **Define chrominance transfer functions ($T_a, T_b$):** Allow the user to specify two separate transfer functions for the chrominance channels $a^*$ and $b^*$ [S1].
4. **Combine results:** Map data values to $L^*$ via $T_L$, map attributes to $a^*$ and $b^*$ via $T_a$ and $T_b$, and combine them into the final color representation [S1].
**Formulas:**
*   **CIE76 Color Difference ($\Delta E_{ab}^*$):** Measures perceptual distance in L*a*b* space [S2].
    $$ \Delta E_{ab}^* = \sqrt{(\Delta L^*)^2 + (\Delta a^*)^2 + (\Delta b^*)^2} $$
    Where $\Delta L^*, \Delta a^*, \Delta b^*$ are the coordinate differences between two colors, and $\Delta E_{ab}^* = 1$ corresponds to the threshold of visual perception [S2].
**Parameters:**
*   **JND Mapping Algorithm:** Used for $T_L$ [S1].
*   **Chrominance Mapping:** User-defined [S1].
**Edge Cases and Pitfalls:**
*   **Independence Assumption:** The method assumes independence between luminance and chrominance JNDs [S1]. This is an approximation because color difference experiments were mostly conducted in low-contrast settings, while intensity JND work relies on monochromatic experiments [S1].
*   **High-Contrast Environments:** The independence approximation may fail in high-contrast environments due to limited perception data [S1].
*   **Color Space Conversion:** Specific conversion formulas or white point handling are not provided in the sources [S1, S2].

## Subtopics

### CIELAB Color Space
CIELAB is a uniform color space recommended by the CIE in 1976, designed so that coordinate distances correspond closely to perceived color differences [S2]. It consists of three orthogonal axes: $L^*$ (lightness, 0–100), $a^*$ (red-green axis), and $b^*$ (yellow-blue axis) [S2]. It can also be represented in cylindrical coordinates as $L^*C^*h^\circ$, where $C^*$ is chroma and $h^\circ$ is hue angle [S2]. Unlike RGB, where equal coordinate distances do not correspond to equal perceived color differences, CIELAB is constructed based on human visual experiments to ensure perceptual uniformity [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Strengths:** Enables independent control of color and brightness, improving perceptual uniformity in volume rendering [S1]. Leverages the perceptual uniformity of the CIELAB space [S2].
*   **Limitations:** Relies on the approximation that luminance and chrominance JNDs are independent, which may not hold in high-contrast environments [S1]. Performance is limited by the scarcity of perception experiments in high-contrast settings [S1].
*   **When to Use:** When perceptual uniformity of both color and intensity is critical, and decoupling these attributes benefits the visualization [S1].
*   **When Not to Use:** In high-contrast environments where the independence assumption is likely to fail [S1].

## Background
The method addresses the lack of perceptual models that account for both color and high contrast simultaneously by treating them as independent aspects [S1]. It builds on the use of color spaces like L*a*b* to separate intensity from chromaticity [S1]. The underlying CIELAB color space was recommended by the CIE in 1976 [S2].

## Sources
[S1] Volume Rendering for High Dynamic Range Displays, https://vccimaging.org/Publications/Ghosh2005VRH/Ghosh2005VRH.pdf, fetched 2026-10-27
[S2] A CIEDE2000-Based Framework for Evaluating Color Fidelity of 3D Gaussian Splatting in Immersive Media, https://doi.org/10.5909/jbe.2026.31.4.542, fetched 2026-10-29
