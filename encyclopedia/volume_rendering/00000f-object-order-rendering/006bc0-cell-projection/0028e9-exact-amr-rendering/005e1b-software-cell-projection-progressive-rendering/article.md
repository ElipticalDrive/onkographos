# Software Cell-Projection Progressive Rendering

Also called: Software Cell-Projection Rendering, Weber et al. (2001a) software method

## Overview
Software Cell-Projection Progressive Rendering is a higher-quality software-based method for rendering Adaptive Mesh Refinement (AMR) data sets that supports progressive refinement [S1, unofficial][S2, unofficial]. It builds on [Exact AMR Rendering](4399-exact-amr-rendering.md) by storing additional per-pixel information during the rendering of individual hierarchy levels, which allows the contribution of refined domain parts to be replaced with a more accurate representation from finer levels [S1, unofficial][S2, unofficial].

## How it works
The method renders AMR hierarchies level-by-level, using stored pixel metadata to manage the transition between coarse and fine representations [S1, unofficial][S2, unofficial].

**Inputs and Outputs:**
*   **Input:** An AMR hierarchy consisting of multiple levels of grids/cells [S1, unofficial][S2, unofficial].
*   **Output:** A rendered image that progressively improves in accuracy as finer levels are processed [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Pixel State:** For each pixel in the output image buffer, additional information is stored while rendering a level of the AMR hierarchy [S1, unofficial][S2, unofficial]. The exact fields of this metadata are not given in the sources, but its purpose is to track which parts of the domain have been covered or need replacement [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Initialize:** Prepare the image buffer and per-pixel metadata structures [G].
2.  **Render Level:** Process a specific level of the AMR hierarchy [S1, unofficial][S2, unofficial].
3.  **Store Metadata:** While rendering the current level, store additional information for each pixel [S1, unofficial][S2, unofficial]. This information identifies the contribution of the current level's cells to the pixel [S1, unofficial][S2, unofficial].
4.  **Replace Contribution:** Use the stored information to identify parts of the domain that are refined by another (finer) hierarchy level [S1, unofficial][S2, unofficial]. Replace the contribution of these parts with a more accurate representation from the finer level [S1, unofficial][S2, unofficial].
5.  **Iterate:** Repeat steps 2-4 for subsequent levels in the hierarchy, progressively refining the image [S1, unofficial][S2, unofficial].

**Parameters:**
*   **Traversal Depth:** The depth into the individual patches of the AMR hierarchy is chosen based on independent criteria (e.g., the number of pixels covered by a voxel) and a measured rendering time for the current frame to achieve interactive rendering rates [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Interactive Rates:** The method must balance quality and speed by dynamically adjusting traversal depth based on measured rendering time [S1, unofficial][S2, unofficial].
*   **Replacement Logic:** The mechanism for "replacing" contributions must correctly handle overlapping regions between hierarchy levels to ensure accuracy [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def software_cell_projection_progressive_rendering(amr_hierarchy, camera, image_buffer):
    # Initialize image buffer and per-pixel metadata structures [G]
    pixel_metadata = [[None] * image_buffer.height for _ in range(image_buffer.width)]

    # Iterate through AMR hierarchy levels
    for level in amr_hierarchy.levels:
        # Render the current level and store per-pixel information
        for cell in level.cells:
            # Project cell to screen coordinates using standard perspective/orthographic projection
            screen_bbox = compute_screen_bbox(cell, camera)
            # Composite cell contribution to image buffer using standard volume accumulation
            accumulate_cell_contribution(cell, camera, image_buffer, screen_bbox)
            # Store additional information for each covered pixel
            for y in range(screen_bbox.y_min, screen_bbox.y_max):
                for x in range(screen_bbox.x_min, screen_bbox.x_max):
                    pixel_metadata[x][y] = record_pixel_contribution(pixel_metadata[x][y], cell)

        # Use stored information to replace contributions of refined parts
        # with more accurate representations from finer levels
        apply_refinement_replacement(pixel_metadata, image_buffer)

        # Check if interactive rate is maintained
        if not check_interactive_rate(measured_render_time):
            # Adjust traversal depth based on criteria like pixels covered by voxel
            adjust_traversal_depth(level, pixels_covered_per_voxel)

def compute_screen_bbox(cell, camera):
    # Standard perspective or orthographic projection of a cubic cell
    # Returns screen-space bounding box
    return {"x_min": 0, "x_max": 100, "y_min": 0, "y_max": 100} # Implementation details not provided [G]

def accumulate_cell_contribution(cell, camera, image_buffer, screen_bbox):
    # Standard volume rendering accumulation for the cell
    pass # Implementation details not provided [G]

def record_pixel_contribution(existing_info, cell):
    # Update metadata to track cell contribution and refinement status
    return {"cell": cell, "refined": False} # Structure inferred [G]

def apply_refinement_replacement(pixel_metadata, image_buffer):
    # Identify pixels where the domain is refined by a finer level
    # and replace the coarse contribution with the finer representation
    pass # Exact replacement logic not provided [G]

def check_interactive_rate(render_time):
    # Check if frame time meets target FPS threshold
    return render_time < 0.033 # Threshold for 30 FPS [G]

def adjust_traversal_depth(level, pixels_covered_per_voxel):
    # Adjust traversal depth based on independent criteria and measured time
    pass # Exact formula not provided [G]
```

## Subtopics

### [Progressive Refinement Cell Projection for AMR Data](24172-progressive-refinement-cell-projection-for-amr-data.md)
Progressive Refinement Cell Projection is a software-based rendering scheme for AMR hierarchies that cell-projects constituent grids either bottom-up (finest to coarsest) or top-down (coarsest to finest) to progressively refine the image. It builds on [Software Cell-Projection Progressive Rendering](17551-software-cell-projection-progressive-rendering.md) by introducing mechanisms to handle the non-uniform grid structure of AMR data, specifically addressing how to skip overlapping regions in bottom-up rendering and how to manage ray-segment metadata for erasure and replacement in top-down rendering.

### Progressive Cell-Projection with Dual Mesh
This variant uses the dual mesh and stitch cells introduced for isosurface extraction to define a C0 continuous interpolation scheme [S2, unofficial]. It utilizes this interpolation method in their progressive cell-projection rendering approach [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method supports interactive rendering rates by dynamically adjusting traversal depth based on measured rendering time and criteria like the number of pixels covered by a voxel [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources. Requires storage for additional per-pixel information during rendering [S1, unofficial][S2, unofficial].
*   **Strengths:** Provides higher-quality rendering of AMR data sets compared to basic cell projection [S1, unofficial][S2, unofficial]. Supports progressive rendering, allowing for interactive refinement [S1, unofficial][S2, unofficial].
*   **Limitations:** Software-based, which may be slower than hardware-accelerated approaches [S1, unofficial]. Requires careful management of per-pixel metadata and replacement logic [S1, unofficial][S2, unofficial].

## Background
The method was described by Weber et al. in 2001a as a software cell-projection-based approach to render AMR data sets in higher quality [S1, unofficial][S2, unofficial]. In later work, Weber et al. (2001c) used the dual mesh and stitch cells introduced for isosurface extraction by Weber et al. (2003a) to define a C0 continuous interpolation scheme and utilized this interpolation method in their progressive cell-projection rendering approach [S2, unofficial]. The method is part of a broader framework for remote, interactive rendering of AMR data, which also includes approaches by Kreylos et al. (2002) that use k-d trees to partition AMR hierarchies into blocks of constant resolution [S1, unofficial][S2, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
