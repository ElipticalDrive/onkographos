# GigaVoxels CUDA-OpenGL Interop Methods
Also called: GigaVoxels Interop Methods, GigaVoxels Interop Performance Methods, Interop Performance Benchmarks, OpenGL/CUDA Interoperability Performance Methods

## Overview
These methods define the data transfer mechanisms between CUDA kernels and the OpenGL rendering pipeline for GigaVoxels, balancing performance with the ability to integrate voxel rendering into triangle-based scenes [S1, unofficial]. Unlike standalone rendering, these methods specifically address the synchronization and format requirements for depth and color buffers to enable correct intersection handling and antialiasing when mixing GigaVoxels with triangle geometry [S1, unofficial].

## How it works
The implementation relies on three distinct configurations for handling input and output data transfers between OpenGL and CUDA [S1, unofficial]. The choice of method depends on whether the GigaVoxels renderer operates in isolation or is composited with a triangle scene [S1, unofficial].

**Inputs and Outputs:** Color and depth buffers for the target pixel window [S1, unofficial].
**Data Structures:** Exact layouts, fields, sizes, and bit packing are Not given in the sources. The methods utilize standard OpenGL/CUDA interop objects: PBO (Pixel Buffer Object) for depth input, OpenGL Texture for color output, and Render Buffer (RB) for color input/output [S1, unofficial].
**Numbered Steps:**
1. **Method 1 (Standalone):** Use an OpenGL Texture for color output, without using depth [S1, unofficial].
2. **Method 2 (RB Color):** Use Render Buffers (RB) for both color input and output [S1, unofficial]. Use a Pixel Buffer Object (PBO) for depth input [S1, unofficial].
3. **Method 3 (Texture Color):** Use a Pixel Buffer Object (PBO) for depth input [S1, unofficial]. Use an OpenGL Texture for color output [S1, unofficial]. The generated texture is semi-transparent, and OpenGL handles alpha-blending [S1, unofficial].
Methods 2 and 3 are best for integrating GigaVoxels into a triangle scene with correct intersection handling and antialiasing [S1, unofficial].
**Formulas:** Not given in the sources.
**Parameters:** Typical window size is 512x512 pixels [S1, unofficial].
**Edge Cases and Pitfalls:** Not given in the sources.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Method 1 yields ~180-190 FPS [S1, unofficial]. Method 2 yields ~242-258 FPS [S1, unofficial]. Method 3 yields ~256-276 FPS [S1, unofficial]. Measurements were taken on a 512x512 pixel window without rendering overhead [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths and Limitations:** Method 1 offers the best performance for standalone voxel rendering [S1, unofficial]. Methods 2 and 3 offer the best performance for integrating GigaVoxels into a triangle scene, providing correct intersection results and antialiasing [S1, unofficial].
*   **When to use it and when not:** Use Method 1 for standalone GigaVoxels rendering [S1, unofficial]. Use Method 2 or Method 3 when integrating GigaVoxels with a triangle scene to ensure correct intersection handling and antialiasing [S1, unofficial].

## Background
These methods were developed as part of the GigaVoxels rendering engine tools to solve the problem of integrating heterogeneous scenes (voxels and triangles) [S1, unofficial]. The work was presented by J. Jaussaud in the thesis "Outils de génération pour le moteur de rendu GigaVoxels" [S1, unofficial].

## Sources
[S1] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
