# GigaVoxels CUDA-OpenGL Interop Methods
Also called: GigaVoxels Interop Methods, GigaVoxels Interop Performance Methods, Interop Performance Benchmarks, OpenGL/CUDA Interoperability Performance Methods

## Overview
These methods define the data transfer mechanisms between CUDA kernels and the OpenGL rendering pipeline for GigaVoxels, balancing performance with the ability to integrate voxel rendering into triangle-based scenes [S1, unofficial]. Unlike standalone rendering, these methods specifically address the synchronization and format requirements for depth and color buffers to enable correct intersection handling and antialiasing when mixing GigaVoxels with triangle geometry [S1, unofficial].

## How it works
The implementation relies on three distinct configurations for handling input and output data transfers between OpenGL and CUDA [S1, unofficial]. The choice of method depends on whether the GigaVoxels renderer operates in isolation or is composited with a triangle scene [S1, unofficial].

### Data Structures and Formats
The methods utilize standard OpenGL/CUDA interop objects:
*   **PBO (Pixel Buffer Object):** A buffer object storing pixel data, used for depth input in Methods 2 and 3.
*   **Texture:** An OpenGL texture object, used for color output in Methods 1 and 3.
*   **Render Buffer (RB):** A renderbuffer object, used for color input and output in Method 2.

### Method 1: Standalone Voxel Rendering
This method is optimized for rendering GigaVoxels without integrating a triangle scene [S1, unofficial].
1.  **Color Output:** Use an OpenGL Texture for color output.
2.  **Depth:** Do not use depth buffers.
3.  **Result:** Best performance for standalone GigaVoxels rendering [S1, unofficial].

### Method 2: Triangle Scene Integration (RB Color)
This method is optimized for integrating GigaVoxels into a triangle scene with correct intersection handling and antialiasing [S1, unofficial].
1.  **Color Input/Output:** Use Render Buffers (RB) for both color input and output.
2.  **Depth Input:** Use a Pixel Buffer Object (PBO) for depth input.
3.  **Result:** Best performance for triangle scene integration with superior intersection results [S1, unofficial].

### Method 3: Triangle Scene Integration (Texture Color)
This method is optimized for integrating GigaVoxels into a triangle scene with correct intersection handling and antialiasing [S1, unofficial].
1.  **Depth Input:** Use a Pixel Buffer Object (PBO) for depth input.
2.  **Color Output:** Use an OpenGL Texture for color output.
3.  **Alpha Blending:** The generated texture is semi-transparent; OpenGL handles the alpha-blending [S1, unofficial].
4.  **Result:** Best performance for triangle scene integration with superior intersection results [S1, unofficial].

### Performance Benchmarks
Performance was measured in frames per second (FPS) on a 512x512 pixel window without rendering overhead [S1, unofficial].

*   **Method 1 (Tex out, no depth):** ~180-190 FPS [S1, unofficial].
*   **Method 2 (RB in/out, PBO depth in):** ~242-258 FPS [S1, unofficial].
*   **Method 3 (PBO depth in, Tex out):** ~256-276 FPS [S1, unofficial].

### Selection Logic
*   Use **Method 1** when rendering GigaVoxels in isolation [S1, unofficial].
*   Use **Method 2** or **Method 3** when integrating GigaVoxels with a triangle scene to ensure correct intersection handling and antialiasing [S1, unofficial].

## Operating characteristics
*   **Performance:** Method 1 yields the lowest FPS (~180-190) but is sufficient for standalone use. Methods 2 and 3 yield significantly higher FPS (~242-276) due to optimized buffer handling for scene integration [S1, unofficial].
*   **Integration:** Methods 2 and 3 are required for correct alpha blending and intersection with triangle geometry [S1, unofficial].
*   **Complexity:** Method 1 is the simplest to implement as it avoids depth buffer synchronization [S1, unofficial]. Methods 2 and 3 require managing PBOs and Render Buffers or Textures, increasing implementation complexity [S1, unofficial].

## Background
These methods were developed as part of the GigaVoxels rendering engine tools to solve the problem of integrating heterogeneous scenes (voxels and triangles) [S1, unofficial]. The work was presented by J. Jaussaud in the thesis "Outils de génération pour le moteur de rendu GigaVoxels" [S1, unofficial].

## Sources
[S1] Outils de génération pour le moteur de rendu GigaVoxels, https://openalex.org/W2797056053, fetched 2026-10-26 (unofficial)
