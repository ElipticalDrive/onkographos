# Forward Projection with Siddon's Algorithm

Also called: ForwardProjectorByBinUsingRayTracing, Ray Tracing (in context of forward projection), Siddon's algorithm for ray tracing

## Overview
Forward Projection with Siddon's Algorithm computes the length of intersection between rays and voxels to project volume data into projection bins [S1]. It sets itself apart from sibling methods by explicitly calculating geometric ray-voxel intersections using Siddon's algorithm rather than relying on iterative reconstruction or simplified binning approximations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume represented as `DiscretisedDensity<3, float>` with voxel data on a Cartesian grid (`VoxelsOnCartesianGrid`) [S1].
*   **Input:** Projection data information of type `ProjDataInfoCylindrical` defining the bin geometry [S1].
*   **Output:** Projection values representing the computed intersection lengths [S1].

**Data Structures:**
*   **Bin:** Stores coordinates and value of a single projection bin [S1].
*   **Line of Interest (LOR):** A ray segment used for tracing [S1].

**Algorithm Steps:**
1.  **Initialization:** Store geometric information from the projection data info and the density image info [S1].
2.  **Ray Tracing:** For each projection bin, determine the corresponding ray path [S1].
3.  **Intersection Calculation:** Use Siddon's algorithm to compute the length of intersection between the ray and each voxel it traverses [S1].
4.  **LOI Handling:** Scale the Line of Interest (LOI) values by dividing them by `voxel_size.x()` by default [S1]. If the preprocessor macro `NEWSCALE` is defined during compilation, this division is skipped [S1].
5.  **Accumulation:** Add the computed intersection lengths to the corresponding bin values [S1].

**Formulas and Parameters:**
*   **Antisymmetry Constraint:** The implementation assumes the s-coordinate is antisymmetric with respect to `tang_pos_num`:
    $$ s(\text{Bin}(\dots, \text{tang\_pos\_num})) = -s(\text{Bin}(\dots, -\text{tang\_pos\_num})) $$
    [S1]
*   **LOI Limit:** A maximum of 3 LORs are traced for each bin [S1].
*   **FOV Radius:** The implementation uses a circular Field of View (FOV) with a radius approximately 1 voxel smaller than the maximum possible [S1].

**Pitfalls and Edge Cases:**
*   **Voxel Size Assumptions:** The implementation assumes x and y voxel sizes are at least as large as the sampling in the tangential direction [S1].
*   **Axial Sampling:** The z-voxel size must be either equal to or exactly twice the sampling in the axial direction of the segments [S1].
*   **Multiple LORs:** If the z-voxel size is exactly twice the sampling in the axial direction, multiple LORs are used to avoid missing voxels [S1]. The exact mechanism for this condition is not detailed in the sources.
*   **Data Type Requirements:** The input image must be of type `VoxelsOnCartesianGrid`, and the projection data info must be of type `ProjDataInfoCylindrical` [S1].

## Subtopics

### [3D Ray Tracing (3DRT)](19579-3d-ray-tracing-3drt.md)
3D Ray Tracing (3DRT) computes tomographic projections and simulates light dose delivery in volumetric additive manufacturing by casting optical rays in three dimensions. It accounts for non-telecentricity and finite etendue, enabling accurate modeling of chief-ray focusing and light cone distribution. It distinguishes itself from this method by explicitly simulating optical system geometry (refraction, aperture stops) and multiple rays per pixel, rather than assuming idealized parallel projection paths. Choose it when accurate optical system modeling is required over idealized parallel assumptions.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Provides accurate geometric intersection lengths for cylindrical projection data [S1].
*   **Limitations:** Restricted to cylindrical projection data info and Cartesian grid voxels; requires specific voxel size ratios for axial sampling [S1].

## Background
This method is implemented in the STIR library as the class `stir::ForwardProjectorByBinUsingRayTracing` [S1]. It is part of the reconstruction building blocks for projection building blocks [S1].

## Sources
[S1] ForwardProjectorByBinUsingRay..., https://stir.sourceforge.net/documentation/doxy/html/classstir_1_1ForwardProjectorByBinUsingRayTracing.html, fetched 2026-10-25
