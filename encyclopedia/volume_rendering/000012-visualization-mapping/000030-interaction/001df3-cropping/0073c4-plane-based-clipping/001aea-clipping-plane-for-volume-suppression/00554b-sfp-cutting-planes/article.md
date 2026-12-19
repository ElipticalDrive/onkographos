# SFP Cutting Planes

Also called: Clipping Box (Planar), Double Clipping, Front and Back Cutting Planes

## Overview
SFP Cutting Planes are virtual planar surfaces used within the Simulated Fluorescence Process (SFP) renderer to suppress portions of a volume dataset, enabling the visualization of internal structures by creating cutaway views [S1, S2]. Unlike standard ray-marching clipping which often relies on a single viewing direction, this method allows for arbitrary positioning and orientation of multiple planes to define exclusion or inclusion regions [S1, S2]. It distinguishes itself from siblings like [Virtual Resection](14289-virtual-resection.md) by integrating directly into the SFP physical light-matter interaction model, where cutting planes modulate the absorption and emission transparencies rather than simply terminating ray integration [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dataset $V$, camera parameters, and a set of cutting plane definitions. Each plane $i$ is defined by parameters $U_i$ specifying its position and orientation [S1, S2].
*   **Output:** Rendered image with voxels outside the defined cutting region suppressed [S1, S2].

**Data Structures:**
The cutting planes are defined by parameters $U$. In the context of the SFP renderer, these parameters specify the plane geometry in object space [S1]. The renderer supports a maximum of 6 cutting planes simultaneously [S2]. Each plane can be placed in an arbitrary position and orientation [S2].

**Algorithm Steps:**
1.  **Initialize Rendering:** Begin the SFP volume rendering process, which interprets image intensity as a distribution of fluorescent dye and models physical light/matter interaction [S2].
2.  **Define Cutting Planes:** Configure the cutting plane parameters $U$. For a double-clipping scenario (exclusion of a slab), specify a front cutting plane parameter $U_a$ and a back cutting plane parameter $U_b$ [S1].
    *   The front plane removes all voxels between the observer and the plane [S1].
    *   The back plane removes all voxels located thereafter (beyond the plane) [S1].
3.  **Evaluate Ray-Plane Intersection:** For each sample point along the ray $\mathcal{R}_p$, determine if the point lies within the region defined by the cutting planes [S1].
    *   If $U_a = U_b$, the configuration specifies a single plane or a specific exclusion/inclusion boundary [S1].
    *   If $a \neq b$, the computation involves determining if the sample point falls between the front and back planes, effectively creating a sub-volume [S1].
4.  **Modulate Transparency:** Apply the cutting plane logic to the SFP transparency model. The cutting planes virtually cut away parts of the image, allowing the viewer to look inside the object [S2]. The "penetration depth" parameter in SFP sets the absorption and emission transparencies for all channels; cutting planes interact with this by effectively setting transparency to zero (or background) for voxels outside the allowed region [S2].
5.  **Composite:** Composite the remaining sample contributions to form the final pixel color [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_sfp_with_cutting_planes(ray, volume, planes, penetration_depth):
    """
    ray: Ray structure with origin and direction
    volume: Volume dataset
    planes: List of plane definitions, each defined by normal n and distance d from origin
            such that plane equation is n . x + d = 0.
            Max 6 planes allowed.
    penetration_depth: Float controlling absorption/emission transparency in SFP model
    """
    color = (0.0, 0.0, 0.0)
    alpha = 0.0
    
    # SFP rendering loop
    t = ray.origin
    while t < ray.max_distance:
        # Sample volume at current position
        voxel_value = volume.sample(t)
        
        # Calculate SFP optical properties based on penetration depth and voxel value
        # This is a simplified representation of the SFP physical model
        absorption, emission = sfp_model(voxel_value, penetration_depth)
        
        # Check if current position t is inside the cutting region
        # For a slab defined by front plane (n_a, d_a) and back plane (n_b, d_b):
        # We assume a specific configuration where we keep voxels BETWEEN two planes.
        # General case: Check against all active planes.
        
        inside_region = True
        for plane in planes:
            # Plane equation: n . x + d = 0
            # Determine side of plane. Logic depends on specific plane orientation setup.
            # Assuming planes are oriented to define a "keep" volume.
            # If a plane is a "front" clipper, we discard points where n . x + d < 0
            # If a plane is a "back" clipper, we discard points where n . x + d > 0
            # The source [S1] implies U_a and U_b define these boundaries.
            
            # Generic check: if the point violates any plane constraint, it is clipped.
            # Note: Exact inequality direction depends on how U_a/U_b are normalized.
            # [G] Assuming standard half-space definition where valid region is n.x + d >= 0
            # for all planes. If specific front/back logic is needed, U_a/U_b distinguish them.
            if plane.normal.dot(t) + plane.distance < 0:
                inside_region = False
                break
        
        if inside_region:
            # Apply SFP transparency and composite
            # SFP uses absorption and emission transparencies
            transmittance = exp(-absorption * ray.step_size)
            contribution = emission * (1.0 - transmittance)
            
            color += contribution * (1.0 - alpha)
            alpha += (1.0 - alpha) * (1.0 - transmittance)
            
            if alpha >= 1.0:
                break
        
        t += ray.step_size
        
    return color
```

**Parameters:**
*   **Maximum Count:** Up to 6 cutting planes can be added simultaneously [S2].
*   **Position/Orientation:** Each cutting plane can be placed in an arbitrary position and orientation [S2].
*   **Penetration Depth:** A parameter in the SFP renderer that sets the absorption and emission transparencies for all channels at the same time [S2].

**Edge Cases and Pitfalls:**
*   **Plane Orientation:** Since planes can be arbitrary, the definition of "front" and "back" relative to the observer must be consistent with the plane normal direction [S1].
*   **Degenerate Planes:** If $U_a = U_b$, the region between them may be empty or ill-defined depending on the implementation of the exclusion/inclusion logic [S1].

## Subtopics

### Virtual Resection
Allows viewing inside the object by virtually resecting tissue. It differs from SFP Cutting Planes by potentially using more complex surface-based clipping rather than just planar cuts, and is often used in medical contexts for surgical planning [14289-virtual-resection.md].

### Selective Cutting
Focuses on selectively cutting specific parts of the volume. It may offer more granular control over which structures are cut compared to the global planar constraints of SFP Cutting Planes [14293-selective-cutting.md].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of sample points along the ray, plus a constant overhead for checking each sample against up to 6 planes [S2].
*   **Memory Complexity:** Minimal additional memory for storing plane parameters (6 planes max) [S2].
*   **Strengths:** Allows for complex cutaway views (wedges, cubes, slices) by combining multiple planes; integrates with the physically-based SFP model for realistic fluorescence rendering [S2].
*   **Limitations:** Limited to planar cuts (though non-planar objects like quadrics are mentioned as an alternative in related literature, SFP specifically highlights planes) [S1, S2]. Performance impact is negligible due to the small number of planes [S2].
*   **When to use:** When realistic fluorescence-based visualization is required and the user needs to expose internal structures using simple planar cuts [S2].
*   **When not to use:** When non-planar clipping surfaces (e.g., spheres, complex meshes) are required, as SFP primarily supports planes [S1].

## Background
The Simulated Fluorescence Process (SFP) volume rendering algorithm interprets image intensity as a distribution of fluorescent dye, modeling physical light/matter interaction to render data as it would appear under similar conditions in reality [S2]. Cutting planes were introduced as a feature in Huygens 19.10 to allow users to virtually cut away parts of the image, enabling internal viewing [S2]. The theoretical basis for using cutting planes in volume visualization, including front and back planes for exclusion/inclusion, was discussed in earlier works on multimodal volume data visualization [S1].

## Sources
[S1] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
[S2] SFP Volume Renderer, https://svi.nl/Huygens-SFP-Renderer, fetched 2026-10-29
