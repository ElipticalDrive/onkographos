# Multi-Seed Streamline Tracking

Also called: Adaptive Stream Line Tracking, ChomboVis Streamline Integration, ChomboVis backward Euler integration, parallel streamline tracking, volume seeding

## Overview
Multi-Seed Streamline Tracking is a vector field visualization method that integrates multiple seed points simultaneously to generate streamlines, often within Adaptive Mesh Refinement (AMR) hierarchies [S1, unofficial]. It solves the problem of visualizing flow connectivity and structure in complex datasets by allowing dense, parallel integration of paths [S2, unofficial]. It sets itself apart from single-seed methods by processing multiple trajectories concurrently, and from static seeding strategies by supporting dynamic or neighborhood-based seed generation [S1, S2, unofficial]. Unlike [Adaptive Streamline Generation](7692-adaptive-streamline-generation.md) which focuses on geometric subdivision of lines, this method focuses on the integration engine and seed distribution logic [S1, S2, unofficial].

## How it works
**Inputs:**
*   A vector field $\mathbf{V}(x, y, z)$, potentially defined on an AMR hierarchy [S1, unofficial].
*   A set of seed points $\mathbf{P}_0 = \{p_1, p_2, ..., p_N\}$ [S1, S2, unofficial].
*   Integration parameters: step length $h$, number of steps $N_{steps}$, and direction (forward or backward) [S1, unofficial].
*   (Optional) Probability thresholds and tissue classification data for DTI applications [S3].

**Outputs:**
*   A set of streamlines, represented as sequences of points or line segments [S1, S2, unofficial].
*   (Optional) Arrow heads at start/end points for display [S2, unofficial].

**Data Structures:**
*   **AMR Hierarchy:** A tree of boxes (grids) with varying resolutions [S1, unofficial].
*   **Seed Point:** A 3D coordinate $(x, y, z)$ and potentially a velocity vector [S1, unofficial].
*   **Integration State:** Current position, current box ID, and integration step counter [S1, unofficial].

**Algorithm Steps:**

1.  **Seed Initialization:**
    *   Generate seed points. This can be done by:
        *   Placing equidistant points along a user-defined rake (line segment) [S1, unofficial].
        *   Seeding a 26-neighbourhood of voxels around a specific seed point [S2, unofficial].
        *   Seeding all points in the data volume at a specified step interval [S2, unofficial].
        *   Using probability-based generation (see Subtopics) [S3].
        *   Using a stylus interface to define a location (see Subtopics) [S4].
    *   For each seed point $p_i$, determine the initial AMR box containing $p_i$ [S1, unofficial].

2.  **Integration Loop:**
    For each active seed point $p_i$ at step $k$ (from $0$ to $N_{steps}-1$):
    a.  **Check Boundary:** Determine if the current position $p_i^{(k)}$ is inside the current AMR box [S1, unofficial].
    b.  **Box Search (if outside):** If $p_i^{(k)}$ is outside the current box, search the AMR hierarchy from finest to coarsest to find a valid box that contains $p_i^{(k)}$ [S1, unofficial]. Update the current box reference [S1, unofficial].
    c.  **Vector Sampling:** Sample the vector field $\mathbf{V}$ at $p_i^{(k)}$ [S1, unofficial].
    d.  **Integration Step:**
        *   Determine direction: forward or backward (using negative vectors) [S1, unofficial].
        *   Update position using Euler integration:
            $$ p_i^{(k+1)} = p_i^{(k)} + h \cdot \mathbf{v} $$
            where $\mathbf{v} = \pm \mathbf{V}(p_i^{(k)})$ [S1, unofficial].
    e.  **Validity Check (DTI specific):** If using probability-based seeding, check if the probability of the new point being within a nerve fibre tract exceeds 60% [S3].
    f.  **Curvature/Length Check (DTI specific):** If the streamline length is below 8.2 mm, discard it [S3].

3.  **Post-Processing:**
    *   Add arrow heads to the start and end of each generated streamline for display purposes [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_streamlines(vector_field, amr_hierarchy, seeds, step_length, num_steps):
    """
    Integrates multiple seed points using backward Euler integration.
    """
    streamlines = []
    for seed in seeds:
        current_pos = seed
        current_box = find_box(amr_hierarchy, current_pos) # [G]
        path = [current_pos]
        for step in range(num_steps):
            if not is_inside_box(current_box, current_pos):
                current_box = search_amr_hierarchy(amr_hierarchy, current_pos) # [G]
                if current_box is None:
                    break
            vector = vector_field.sample(current_pos, current_box) # [G]
            # Direction flag assumed passed or global; 1 for forward, -1 for backward [S1, unofficial]
            direction = 1.0 
            next_pos = current_pos + step_length * direction * vector
            current_pos = next_pos
            path.append(current_pos)
        streamlines.append(path)
    return streamlines

def find_box(amr_hierarchy, point):
    for box in amr_hierarchy.leaf_boxes:
        if box.contains(point):
            return box
    return None # [G]

def search_amr_hierarchy(amr_hierarchy, point):
    for level in amr_hierarchy.levels_descending():
        for box in level.boxes:
            if box.contains(point):
                return box
    return None # [G]

def is_inside_box(box, point):
    return box.min_x <= point.x <= box.max_x and \
           box.min_y <= point.y <= box.max_y and \
           box.min_z <= point.z <= box.max_z
```

**Parameters:**
*   **Step Length ($h$):** User-specified [S1, unofficial].
*   **Number of Steps:** User-specified [S1, unofficial].
*   **DTI Probability Threshold:** 60% [S3].
*   **DTI Minimum Length:** 8.2 mm [S3].

**Edge Cases and Pitfalls:**
*   **AMR Boundary Crossing:** If the integration step crosses a box boundary, the algorithm must correctly identify the new box by searching from finest to coarsest [S1, unofficial].
*   **Depth Ambiguity:** When seeding from a MIP (Maximum Intensity Projection) view, depth ambiguity can occur; seeding with greater precision on the cut-view display window overcomes this [S2, unofficial].
*   **Performance:** Seeding all points in the volume at a specified interval is noted as "quite slow" [S2, unofficial].
*   **Eigenvalue Ambiguity:** In tensor fields, the sign of eigenvectors is arbitrary; taking backward steps can help overcome this ambiguity [S2, unofficial].

## Subtopics

### [Dynamic Seeding Controller](24496-dynamic-seeding-controller.md)
The Dynamic Seeding Controller is a mechanism within the AUFLIC algorithm that governs seed distribution in a Single Cycle Advection Period (SCAP) to prevent redundant pathline copying or reuse while maintaining dense value scattering coverage. It decouples seed distribution from strict pixel-based image space and frame timing, using temporal and spatial flexibilities to release seeds along known pathlines, thereby reducing the number of seeds that require brute-force advection. It sets itself apart from static seeding strategies by dynamically balancing the trade-off between pathline reuse and advection to ensure a nearly constant frame rate and prevent computational cost fluctuations.

### Probability-based Seed Point Generation
A method to compute the probability that a sample point represents grey matter, white matter, or Cerebral Spinal Fluid (CSF) to determine seed points for streamline integration [S3]. It solves the problem of identifying nerve fibre tracts within multi-dimensional diffusion tensor data [S3]. The probability function is the weighted product of two separate probability functions: one for diffusion anisotropy and one for mean diffusivity [S3].
$$ P_{total} = P_{anisotropy} \times P_{mean\_diffusivity} $$
[S3]
Potential seed points are generated in the vicinity of a sample point, where the number of points is determined by the computed probability [S3]. At each integration step, the method tests whether the probability of being within a nerve fibre tract exceeds 60%; if not, the integration may be invalid [S3]. The method creates around 9500 start points from 1 million voxels [S3]. Final fibre tracts must exceed a minimum length of 8.2 mm, and maximum allowed curvature is controlled [S3].

### Stylus Seeding
A technique for exploring vector field datasets where the stylus acts as a particle source, generating particles that follow the vector field from a user-defined location [S4]. The stylus effector defines the location where particles are generated, and can be positioned within the dataset by looking through the handheld window [S4]. A number of particles are generated at the defined location, offset slightly in time or space so their trajectories do not completely overlap [S4]. The moving particle cloud provides a way to visually identify structures in the vector field [S4].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of seed points and integration steps [S1, S2, unofficial]. Seeding all volume points is noted as "quite slow" [S2, unofficial].
*   **Memory Complexity:** Linear with respect to the number of active streamlines and their lengths [S1, unofficial].
*   **Performance:** The method is designed for parallel processing ("parallel streamline tracking") [S1, unofficial]. Performance depends heavily on the efficiency of the AMR box search [S1, unofficial].
*   **Strengths:** Handles AMR hierarchies effectively [S1, unofficial]. Allows for dense visualization of flow connectivity [S2, unofficial]. Dynamic seeding can maintain constant frame rates [S1, unofficial].
*   **Limitations:** Seeding all volume points is slow [S2, unofficial]. Requires careful handling of AMR boundaries [S1, unofficial].
*   **When to use:** When visualizing flow in AMR data [S1, unofficial] or when dense connectivity analysis is needed [S2, unofficial].
*   **When not to use:** When real-time interaction with very large volumes is required and seeding all points is attempted [S2, unofficial].

## Background
The method originates from ChomboVis, a visualization tool for Adaptive Mesh Refinement (AMR) data [S1, unofficial]. It was developed by researchers associated with the Center for Computational Sciences and Engineering (CCSE) [S1, unofficial]. The technique is also referenced in the context of AngioTool for MRI vector and tensor fields [S2, unofficial], and in Diffusion Tensor Imaging (DTI) for brain anatomy visualization [S3]. The stylus-based interaction was presented in a 2014 paper on portable interfaces for volumetric data [S4].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Angiotool : a tool for interactive visualization of MRI vector and tensor fields, https://doi.org/10.82444/warw.33642268, fetched 2026-10-26 (unofficial)
[S3] PDF DTI Volume Rendering Techniques for Visualising the Brain Anatomy, https://www.cs.auckland.ac.nz/~burkhard/Publications/CARS05_WuenscheLindenHolmberg.pdf, fetched 2026-10-29
[S4] A portable interface for tangible exploration of volumetric data, https://doi.org/10.1145/2671015.2671130, fetched 2026-10-29
