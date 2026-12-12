# Neural Reflectance and Visibility Fields

Also called: Neural Visibility Fields

## Overview
Neural Reflectance and Visibility Fields trains a Multi-Layer Perceptron (MLP) to approximate light source visibility for any input 3D position and 2D incident light direction [S1, unofficial]. It enables the recovery of a scene's relighting model from images with pronounced shadows and self-occlusion effects [S1, unofficial]. The visible light MLP requires only one query per incident light direction [S1, unofficial].

## How it works
The method uses an MLP to map spatial coordinates and light directions to visibility values [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A 3D position and a 2D incident light direction [S1, unofficial].
*   **Output:** The approximated light source visibility [S1, unofficial].

**Data Structures:**
*   **Visibility MLP:** A feed-forward neural network used to approximate visibility [S1, unofficial]. The exact architecture (layer sizes, activation functions) is not specified in the sources [S1, unofficial].

**Algorithm Steps:**
1.  **Training:** Train the MLP to approximate light source visibility for any input 3D position and 2D incident light direction [S1, unofficial].
2.  **Querying:** Query the trained MLP once per incident light direction to recover the scene's relighting model from images with pronounced shadows and self-occlusion effects [S1, unofficial].

**Formulas:**
*   The exact mathematical formulation is not provided in the sources [S1, unofficial].

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   Not given in the sources.

## Subtopics

### NeuTex Reflectance Fields Extension
This variant extends the neural texture mapping framework to regress reflectance parameters instead of direct radiance [S2]. It modifies the geometry network $F_\sigma$ to jointly regress volume density and surface normal $\mathbf{n}$ at each shading point [S2]. The texture regression network $F_{tex}$ is changed to regress reflectance parameters $\mathbf{r}$ in texture space rather than outputting radiance $\mathbf{c}$ directly [S2]. The central texture mapping and inverse mapping networks remain unchanged [S2]. This approach integrates with reflectance-aware volume rendering, which computes radiance from shading properties (normal, reflectance) under given viewing and lighting conditions [S2]. This allows for high-quality BRDF texture extraction and realistic rendering with BRDF editing [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method enables recovery of a scene's relighting model from images with pronounced shadows and self-occlusion [S1, unofficial]. It requires only one query per incident light direction [S1, unofficial].
*   **Strengths:** Efficient relighting via single query per light direction; handles self-occlusion [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** When relighting from a few viewpoints is required and shadows/occlusions are prominent [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method is discussed in reviews of neural rendering and hardware acceleration [S1, unofficial]. It relates to implicit scene representations such as DeepSDF and Scene Representation Networks (SRNs) [S1, unofficial]. The reflectance variant connects to Neural Reflectance Fields, which reconstructs BRDFs from flash images [S2]. The NeuTex extension applies neural texture mapping to volumetric neural rendering for BRDF extraction [S2].

## Sources
[S1] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S2] NeuTex: Neural Texture Mapping for Volumetric Neural Rendering, https://doi.org/10.1109/cvpr46437.2021.00704, fetched 2026-10-26
