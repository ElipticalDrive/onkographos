# Octant-Based Navigation

Also called: Fractal navigation, Octree-like navigation

## Overview
Octant-Based Navigation is an interactive exploration method for 3D volumes where data is mapped via a Hilbert curve, leveraging the curve's fractal self-similarity to organize the volume into an octree-like structure [S1, unofficial][S2, unofficial]. It solves the problem of losing spatial orientation when navigating inherently 1D data (such as genomic sequences) embedded in 3D space by coupling volumetric zooming with 1D context bars [S1, unofficial][S2, unofficial]. It differs from standard volume navigation by explicitly mapping the hierarchical subdivision of the 3D view to the linear sequence index, allowing users to zoom into specific octants while maintaining a clear view of their position within the global sequence [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume grid where voxels store 1D sequence data (e.g., similarity scores for multiple channels) mapped via a Hilbert curve [S1, unofficial][S2, unofficial]. The volume represents a contiguous portion of the total sequence [S1, unofficial][S2, unofficial].
*   **Output:** A rendered 3D view of the current sequence portion, overlaid with navigation controls (1D context bars, markers, and octant selection regions) [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Volume Grid:** A 3D array of voxels [S1, unofficial][S2, unofficial]. Each voxel contains data for three channels (typically nucleotide bases or similarity scores) [S2, unofficial].
*   **1D Context Bars:** Two horizontal bars displayed alongside the volume:
    *   **Upper Bar:** Represents the complete sequence range [S1, unofficial][S2, unofficial].
    *   **Lower Bar:** Represents the currently displayed sequence portion [S1, unofficial][S2, unofficial].
*   **Annotations:** Rectangular regions on the lower bar indicating specific features (e.g., genes) [S2, unofficial].

**Steps:**
1.  **Initialization:** Display the 3D volume representing the full sequence (or a default subset) [S1, unofficial][S2, unofficial]. Display the 1D context bars: the upper bar for the complete sequence and the lower bar for the current view [S1, unofficial][S2, unofficial].
2.  **Highlighting:** Highlight the region in the upper bar that corresponds to the data currently visible in the 3D volume [S1, unofficial][S2, unofficial]. This region is visually connected to the lower bar to indicate correspondence [S1, unofficial][S2, unofficial].
3.  **Zooming In (Octant Selection):** The currently displayed cubic sequence portion is conceptually divided into eight octants [S1, unofficial][S2, unofficial]. The user selects an octant by clicking on the corresponding region in the 3D volume or on the corresponding segment of the lower 1D bar [S1, unofficial][S2, unofficial]. The view updates to display only the selected octant at a higher level of detail [S1, unofficial][S2, unofficial].
4.  **Zooming Out:** The user moves to the next lower level of detail, expanding the view to include neighboring octants [S1, unofficial][S2, unofficial].
5.  **Shifting:** The selected octant can be shifted by half its size in both directions (along the sequence axis) to adjust the view without changing the zoom level [S2, unofficial].
6.  **Linear Traversal (Marker):** A vertical line marker is displayed on the 1D sequence representation [S1, unofficial][S2, unofficial]. The user drags this marker horizontally to move through the volume along the Hilbert curve path [S1, unofficial][S2, unofficial]. The 3D view updates to show the data at the marker's current position [S1, unofficial][S2, unofficial].
7.  **Data Inspection:** At the marker position, similarity scores for all three channels are displayed using a bar graph [S2, unofficial]. 1D plots for all three channels are drawn as red, blue, and green curves using the volume's background color [S2, unofficial].

**Parameters:**
*   **Octant Division:** The volume is always divided into 8 equal sub-cubes (octants) for navigation [S1, unofficial][S2, unofficial].
*   **Shift Step:** Half the size of the current displayed octant [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Orientation Loss:** Navigating in 3D space can cause users to lose track of the 1D sequence position [S1, unofficial][S2, unofficial]. The 1D context bars are essential to mitigate this [S1, unofficial][S2, unofficial].
*   **Fractal Nature:** The method relies on the fractal self-similarity of the Hilbert curve; if the data mapping does not preserve this property, the octant-based zooming may not correspond to contiguous sequence segments [S1, unofficial][S2, unofficial].

## Subtopics

### Octree-Based Navigation with 1D Context Bars
A specific implementation variant that combines the octree-like zooming structure with detailed 1D context bars to maintain orientation [S2, unofficial]. It is distinguished by the inclusion of yellow rectangular annotations on the lower bar and the display of multi-channel similarity scores as bar graphs and 1D line plots at the marker position [S2, unofficial]. It is chosen when users need to inspect specific sequence features (annotations) and multi-channel data values while navigating [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Navigation operations (zooming, shifting, marker movement) are $O(1)$ relative to the total sequence length, as they involve updating the view frustum and re-rendering the current octant [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides intuitive navigation for 1D data embedded in 3D; maintains spatial context through 1D bars; leverages GPU parallelism for interactive frame rates [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires the data to be mapped via a space-filling curve (Hilbert) to support the octree structure; 3D representation of 1D data can still be cognitively demanding without the 1D aids [S1, unofficial][S2, unofficial].
*   **When to Use:** Exploring large genomic alignments or other 1D datasets where spatial coherence and sequence position are critical [S1, unofficial][S2, unofficial].

## Background
The method was developed by Nameeta Shah, Scott E. Dillard, Gunther H. Weber, and Bernd Hamann [S1, unofficial][S2, unofficial]. It was applied to multiple alignment datasets created using MLAGAN, specifically the Stem Cell Leukemia (SCL) dataset, which contains 150,000 basepairs from five species [S1, unofficial][S2, unofficial]. The approach leverages the fractal nature of the Hilbert curve, as described by Sagan [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume visualization of multiple alignment of genomic DNA, https://digital.library.unt.edu/ark:/67531/metadc780327/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
[S2] Volume visualization of multiple alignment of large genomicDNA, https://digital.library.unt.edu/ark:/67531/metadc887169/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
