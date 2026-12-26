# Cutaways

Also called: Cut-away views

## Overview
Cutaways are an illustrative volume rendering technique where occluding objects are removed to reveal the structure of interest [S1, book]. They solve the problem of visual obstruction in complex volumetric scenes by selectively suppressing background elements [S1, book]. Unlike ghosting, which reduces opacity to preserve spatial context, cutaways completely suppress the occluding regions [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset partitioned into three logical sets: Selection (object of interest), Ghost (original position of selection), and Background (occluding environment) [S1, book].
*   **Output:** A rendered image where background voxels are suppressed based on an importance function [S1, book].

**Data Structures:**
The method relies on a static importance function $I(\mathbf{x})$ to partition the dataset into logical sets [S1, book]. In the simplified VolumeShop setup, this function is pre-computed and static to avoid costly per-voxel importance compositing [S1, book]. Exact data layout, field sizes, and bit packing are Not given in the sources.

**Steps:**
1.  **Partition Dataset:** Assign each voxel $\mathbf{x}$ to the Selection, Ghost, or Background set using the static importance function $I(\mathbf{x})$ [S1, book].
2.  **Apply Cutaway to Background:** For voxels belonging to the Background set, compute the final opacity using the ghosting factor $\alpha$ [S1, book].
3.  **Independent Definition:** Apply cutaway criteria independently for the Ghost and Selection objects if the scene requires it [S1, book].
4.  **Composite:** Render the remaining voxels using standard front-to-back volume rendering [G].

**Formulas:**
The output opacity $O_{\text{out}}(\mathbf{x})$ for a voxel $\mathbf{x}$ is computed as:
$$
O_{\text{out}}(\mathbf{x}) = 
\begin{cases} 
(1 - \alpha) \cdot O_{\text{orig}}(\mathbf{x}) & \text{if } \mathbf{x} \in \text{Background} \\
O_{\text{orig}}(\mathbf{x}) & \text{otherwise}
\end{cases}
$$
where $O_{\text{orig}}(\mathbf{x})$ is the original voxel opacity and $\alpha \in [0, 1]$ is the ghosting/cutaway factor [S1, book].

**Parameters:**
*   **Ghosting/Cutaway Factor $\alpha \in [0, 1]$:** Controls opacity suppression for Background voxels. $\alpha = 0$ yields no ghosting (standard rendering), while $\alpha = 1$ yields a full cutaway view (complete suppression of occluding structures) [S1, book].
*   **Importance Function:** Static definition used to skip costly compositing [S1, book].
*   Typical parameter values are Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Static importance functions sacrifice dynamic adaptability for rendering efficiency [S1, book].
*   **Boundaries:** Care must be taken to ensure cutaway boundaries do not inadvertently clip the Selection or Ghost [S1, book].

## Subtopics

### Feature-Based Cut-Aways
A technique to remove portions of Regions of Interest (ROIs) using axis-aligned, surface-aligned, or feature-based (segment-aligned) cuts [S2, unofficial]. What sets it apart from axis-aligned or surface-aligned cuts is its use of feature data to preserve ROI geometry [S2, unofficial]. Choose it when obscuring features must be removed without altering the target structure's shape [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Efficient implementation due to static importance function, avoiding costly per-voxel importance compositing [S1, book].
*   **Memory Complexity:** Requires storage for the static importance function [S1, book].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficient removal of occluding objects; clear revelation of structures of interest [S1, book].
*   **Limitations:** Complete removal of background may reduce spatial context compared to ghosting [S1, book].
*   **When to Use:** When the primary goal is to reveal internal structures obscured by external objects, and spatial context preservation is secondary [S1, book].
*   **When Not to Use:** When maintaining a strong sense of the object's position within the larger scene is critical, ghosting is preferred over complete cutaway [S1, book].

## Background
Cutaways are frequently found in information visualization and are an important tool employed by illustrators [S1, book]. Viola et al. introduced importance-driven volume rendering, a general framework for determining which object is to be cut using an importance function [S1, book]. VolumeShop's simplified three-object setup allows a static definition of this importance function, enabling efficient implementation [S1, book]. Correa et al. demonstrated the value of using feature data for generating cut-away views of 3-D volumetric data, including axis-aligned, surface-aligned, and feature-based cuts [S2, unofficial].

## Sources
[S1] Illustrative Focus+Context Approaches in Interactive Volume Visualization, https://doi.org/10.4230/dfu.sciviz.2010.136, fetched 2026-10-26 (book)
[S2] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
