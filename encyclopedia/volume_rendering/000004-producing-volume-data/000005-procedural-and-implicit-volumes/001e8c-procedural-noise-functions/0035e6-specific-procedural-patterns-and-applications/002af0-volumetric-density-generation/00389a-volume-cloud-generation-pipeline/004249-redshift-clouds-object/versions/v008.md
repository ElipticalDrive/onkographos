# Redshift Clouds Object
Also called: Redshift Clouds
## Overview
The Redshift Clouds Object generates entire procedural skies [S1]. It distinguishes itself by offering two rendering modes: a "fast mode" that renders the cloud deck as a clever background, and a "fully volumetric mode" that allows geometry such as skyscrapers or aircraft to pierce the cloud layer and be lit by it [S1]. Unlike the Redshift Environment Object, which fills the scene or a height-limited layer with a homogeneous scattering medium for atmospheric haze and god rays, the Clouds Object is dedicated to procedural sky generation [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** Scene parameters defining the sky volume [S1].
*   **Output:** Rendered image with volumetric sky effects [S1].
**Data Structures:**
Not given in the sources.
**Steps:**
1.  **Mode Selection:** The user selects between "fast mode" and "fully volumetric mode" [S1].
2.  **Fast Mode Execution:** The cloud deck is rendered as a clever background [S1].
3.  **Fully Volumetric Mode Execution:** The cloud layer is treated as a full volume, allowing geometry to pierce it and be lit by it [S1].
**Formulas:**
Not given in the sources.
**Parameters:**
Not given in the sources.
**Edge Cases and Pitfalls:**
Not given in the sources.
## Subtopics
**Redshift Environment Object** [10721-redshift-environment-object.md]: A procedural volume primitive that fills the entire scene or a height-limited layer with a homogeneous scattering medium, eliminating the need for voxel data [S1]. It is primarily used for volumetric lighting, specifically god rays, which are visible light beams created when light passes through a thin scattering medium [S1]. Unlike the Redshift Clouds Object, which generates procedural skies, the Environment Object provides a uniform background medium that interacts with light sources to create visible light shafts and volumetric shadows [S1]. Choose it for atmospheric haze and light shafts rather than sky generation.
## Operating characteristics
*   **Performance:** The "fast mode" is optimized for speed by rendering the cloud deck as a background [S1].
*   **Use Cases:** Ideal for simulating procedural skies where camera or geometry may penetrate the cloud layer [S1].
*   **Limitations:** Specific performance metrics, resolution limits, or computational costs are not provided.
## Background
The Redshift Clouds Object is a dedicated tool for generating entire procedural skies [S1].
## Sources
[S1] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
