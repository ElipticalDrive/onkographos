# Voxel Simplification for LOD

Also called: Proposed Voxel Simplification Method

## Overview
This method approximates a triangular model to varying levels of detail (LOD) by converting it into a sparse voxel octree representation of a $C^0$-continuous signed distance field (SDF) [S1, unofficial]. It solves the problem of storing high-detail geometry efficiently by using an incremental simplification of function values based on a novel error metric that minimizes surface approximation error [S1, unofficial]. Unlike methods requiring pre-generated distinct model versions, this approach determines LOD dynamically by viewer distance, eliminating the computational overhead of loading different assets [S1, unofficial].

## How it works
**Inputs:** A triangular mesh model [S1, unofficial].
**Outputs:** A sparse voxel octree representing a multi-resolution signed distance field, along with a stitching algorithm to combine LODs into a watertight model [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** Represented as an octree, which is a recursive uniform subdivision of cubes into eight smaller cubes [S1, unofficial].
*   **Implicit Representation:** Stores $C^0$-continuous signed distance field values [S1, unofficial]. Voxels are stored at different octree depths based on the error in the implicit representation [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Start with an initial guess for the subdivision depth of the octree domain [S1, unofficial].
2.  **Conversion:** Convert the input triangular mesh into the implicit $C^0$-continuous signed distance field representation [S1, unofficial].
3.  **Hierarchical Simplification:**
    *   Decompose the function values hierarchically as a multi-resolution function [S1, unofficial].
    *   Use a novel error metric to evaluate the simplification of a group of fine voxels to their parent coarse voxel [S1, unofficial].
    *   The error metric measures how much the coarse voxel differs from the original fine voxels [S1, unofficial].
    *   Perform simplification to minimize this metric as much as possible [S1, unofficial].
    *   Store voxels at varying depths in the octree based on this error [S1, unofficial].
4.  **Stitching:** Combine multiple levels of detail together using a stitching algorithm to achieve a watertight model [S1, unofficial].

**Parameters:**
*   **Initial Subdivision Depth:** An initial guess for the octree depth [S1, unofficial]. Not given in the sources.
*   **Error Metric:** A novel metric designed to minimize surface simplification error [S1, unofficial]. The exact mathematical formula is not provided in the abstract/notes [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The method relies on offline processing steps for simplification [S1, unofficial].
*   The stitching algorithm is required to ensure watertightness when combining LODs [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** The method provides a memory-efficient voxel structure capable of representing very detailed models [S1, unofficial].
*   **Performance:** Achieves good surface approximation with fewer voxels by introducing a novel metric and adaptive simplifications [S1, unofficial].
*   **Strengths:**
    *   Does not require different versions of a model for different LODs [S1, unofficial].
    *   LOD is determined by viewer distance [S1, unofficial].
    *   Supports interpolation and filtering [S1, unofficial].
    *   Enables rendering via ray tracing algorithms [S1, unofficial].
*   **Limitations:** Requires offline processing steps for simplification [S1, unofficial].
*   **When to use:** When memory efficiency is critical for high-detail models and dynamic LOD based on viewer distance is desired without pre-computed asset variants [S1, unofficial].
*   **When not to use:** When online, real-time simplification is required without offline preprocessing [S1, unofficial].

## Background
This method was proposed in a thesis from Utrecht University [S1, unofficial]. It addresses the problem of voxel-based rendering where traditional methods take up significant memory with little geometric structure benefit [S1, unofficial]. The research aims to balance structure based on surface representation accuracy [S1, unofficial].

## Sources
[S1] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
