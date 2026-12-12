# Voxel Occupancy Model

Also called: Material-Occupancy Model

## Overview
The Voxel Occupancy Model is a 3D data representation where each voxel is defined by a discrete material identifier and a continuous occupancy value in the range $[0, 1]$ [S1, unofficial]. It solves the problem of representing volumetric geometry with sub-voxel detail and tooling flexibility (such as erosion) on low-end platforms, where pure material models lack granularity and Signed Distance Fields (SDFs) introduce unnecessary complexity [S1, unofficial]. It is distinguished from its siblings by its explicit separation of material identity and geometric density, allowing the material to influence surface shaping beyond simple texture application [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of voxels [G].
*   **Output:** A structured memory layout representing the volume, typically consumed by a meshing algorithm or renderer [S1, unofficial].

**Data Structures:**
Each voxel stores two fields, totaling 2 bytes:
1.  **Material Index:** An 8-bit unsigned integer representing an index into a global material table [S1, unofficial].
2.  **Occupancy:** An 8-bit unsigned integer representing the density of matter within the voxel [S1, unofficial].

**Numbered Steps:**
1.  Initialize the voxel grid with the "Air" material and occupancy 0 [G].
2.  For each voxel to be populated:
    a. Determine the appropriate material from the material table based on the terrain or object type [G].
    b. Calculate the occupancy value based on the desired density or surface proximity [G].
    c. Quantize the occupancy $P_o$ to an 8-bit integer $v$ using $v = \lfloor 256.0 \cdot P_o - 1 \rfloor$ [S1, unofficial].
    d. Store the material index and $v$ in the voxel's memory slot [S1, unofficial].
3.  [G] Ensure the material table is loaded and accessible during meshing.

**Formulas:**
The occupancy value $v \in [0, 255]$ is decoded into a floating-point probability $P_o \in [0, 1]$ using the following logic [S1, unofficial]:
*   If the Material Index corresponds to the explicit "Air" material, $P_o = 0.0$ [S1, unofficial].
*   Otherwise, $P_o = \frac{v + 1}{256.0}$ [S1, unofficial].
This encoding ensures that $P_o$ is precisely represented in floating point, avoiding the quantization error inherent in $v/255$ [S1, unofficial].

**Parameters:**
*   Material table size: 23 entries [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Ambiguity:** There is an inherent ambiguity in representing empty space. The model resolves this by using an explicit "Air" material, where occupancy is ignored and forced to 0.0 [S1, unofficial].
*   **Sharp Edges:** Discarding Hermite data (which allowed precise sharp edges via boolean operations) means sharp edges must be reclaimed through material definitions that shape the terrain around the voxel [S1, unofficial].
*   **Matter Overflow:** Occupancy 1 does not imply a cubic shape; matter "overflows" between voxels during meshing, meaning the visual representation depends on the meshing algorithm's handling of adjacent high-occupancy voxels [S1, unofficial].

## Subtopics

### [Gaussian Process Occupancy Model](23173-gaussian-process-occupancy-model.md)
The Gaussian Process Occupancy Model defines voxel occupancy as the probability that a point lies on or inside an object, derived from a Gaussian Process over a geometric classification function.

## Operating characteristics
*   **Memory:** 2 bytes per voxel (1 byte material, 1 byte occupancy) [S1, unofficial].
*   **Complexity:** Storage is $O(N)$ where $N$ is the number of voxels. Access is $O(1)$ [G].
*   **Strengths:** Low memory footprint; supports sub-voxel tooling (e.g., erosion) which pure material models lack; simpler mental model than SDFs [S1, unofficial].
*   **Limitations:** Cannot represent sharp edges as precisely as Hermite data; occupancy 1 is not geometrically cubic; requires a meshing algorithm to interpret the occupancy values [S1, unofficial].

## Background
The model was developed for voxel terrain systems targeting low-end platforms, where storage efficiency and tooling flexibility were critical [S1, unofficial]. It was chosen over Hermite data (due to API complexity), SDFs (due to mental model complexity and similar results), and pure material models (due to lack of sub-voxel flexibility) [S1, unofficial]. The specific implementation details, including the 23-entry material table and the $(v+1)/256$ decoding, are documented in a 2017 blog post by Zeux [S1, unofficial].

## Sources
[S1] Voxel terrain: storage, https://zeux.io/2017/03/27/voxel-terrain-storage/, fetched 2026-10-29 (unofficial)
