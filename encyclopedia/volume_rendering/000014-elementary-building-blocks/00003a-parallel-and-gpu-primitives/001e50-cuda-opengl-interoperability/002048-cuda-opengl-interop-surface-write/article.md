# CUDA-OpenGL Interop Surface Write

Also called: CUDA OpenGL Texture Access, Direct GL Texture Write from CUDA, Surface Write via CUDA Interop

## Overview
A technique to allow CUDA kernels to write directly to OpenGL 3D textures using CUDA surface objects [S2, unofficial]. It writes directly to an OpenGL texture from a CUDA kernel using CUDA graphics interop, avoiding intermediate device buffers [S3, unofficial]. This method bypasses CPU-GPU data transfer for the final image by ensuring the OpenGL texture shares the same GPU memory location as the CUDA surface [S1]. It differs from [CUDA-OpenGL Interop Texture Copy](1739-cuda-opengl-interop-texture-copy.md), which performs bulk `cudaMemcpy3D` transfers instead of per-voxel kernel writes [S4, unofficial].

## How it works
**Inputs:** OpenGL texture ID, CUDA module containing the surface reference, voxel coordinates, and color/value data [S2, unofficial].
**Outputs:** Updated OpenGL 3D texture contents [S2, unofficial].

**Data Structures:**
*   **Host-side:**
    *   `GLuint glTex`: OpenGL texture object.
    *   `CUgraphicsResource cudaTex`: Registered CUDA graphics resource.
    *   `CUarray cudaArray`: Mapped CUDA array representing the texture memory.
    *   `CUsurfref cudaSurfRef`: Surface reference object linked to the array.
*   **Device-side:**
    *   `surface voxelGrid`: A device-scope surface object bound to the mapped array [S2, unofficial].

**Steps:**
1.  **Create OpenGL Texture:** Generate a texture using `glGenTextures` and bind it as `GL_TEXTURE_3D` [S2, unofficial]. Set minification and magnification filters to `GL_NEAREST` [S2, unofficial]. Allocate storage using `glTexImage3D` with internal format `GL_R8`, format `GL_RED`, and type `GL_FLOAT` [S2, unofficial]. (Note: Source [S3, unofficial] alternatively creates an RGBA8 texture.)
2.  **Register with CUDA:** Call `cuGraphicsGLRegisterImage` passing the OpenGL texture ID, target `GL_TEXTURE_3D`, and flags `CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST` [S2, unofficial]. Source [S3, unofficial] uses `cudaGraphicsRegisterFlagsSurfaceLoadStore` for surface writes or `cudaGraphicsRegisterFlagsWriteDiscard` otherwise.
3.  **Map Resource:** Call `cuGraphicsMapResources` with the registered resource [S2, unofficial]. Retrieve the mapped CUDA array using `cuGraphicsSubResourceGetMappedArray` [S2, unofficial]. Call `cuGraphicsUnmapResources` immediately after retrieving the array to release the mapping [S2, unofficial].
4.  **Bind Surface:** Obtain the surface reference from the CUDA module using `cuModuleGetSurfRef` [S2, unofficial]. Set the mapped array to this reference using `cuSurfRefSetArray` [S2, unofficial].
5.  **Launch Kernel:** Launch a CUDA kernel where the device surface `voxelGrid` is active [S2, unofficial]. The kernel writes data to the surface object bound to the mapped array, which shares memory with the OpenGL texture [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Host-side setup
glTex = glGenTextures(1)
glBindTexture(GL_TEXTURE_3D, glTex)
glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
glTexImage3D(GL_TEXTURE_3D, 0, GL_R8, size, size, size, 0, GL_RED, GL_FLOAT, None)

cudaTex = cuGraphicsGLRegisterImage(glTex, GL_TEXTURE_3D, CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST)
cuGraphicsMapResources(1, cudaTex, 0)
cudaArray = cuGraphicsSubResourceGetMappedArray(cudaTex, 0, 0)
cuGraphicsUnmapResources(1, cudaTex, 0)

cudaSurfRef = cuModuleGetSurfRef(module, "voxelGrid")
cuSurfRefSetArray(cudaSurfRef, cudaArray, 0)

# Device-side kernel execution
# launch kernel with voxel coordinates and color value
# kernel writes via surf3Dwrite(color, voxelGrid, voxel.x, voxel.y, voxel.z)
```

**Formulas:**
*   Write Operation: `surf3Dwrite(color, voxelGrid, x, y, z)` maps a scalar or vector value to the 3D surface at integer voxel coordinates $(x, y, z)$ [S2, unofficial].

**Parameters:**
*   Texture Format: `GL_R8` / `GL_RED` / `GL_FLOAT` [S2, unofficial].
*   Flags: `CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Precision: The source code example uses `GL_FLOAT` type with `GL_R8` internal format, which is contradictory in standard OpenGL since `R8` implies 8-bit integer storage [S2, unofficial].
*   Resource State: The resource must be unmapped before the OpenGL context uses the texture for rendering, and unmapped before CUDA writes if mapped by another context, though the example unmaps immediately after getting the array [S2, unofficial].

## Subtopics

### CUDA-OpenGL Interop Texture Copy
Copies a 3D volume of float data from device memory into a registered OpenGL 3D texture via CUDA interop, mapping the resource, performing a 3D memory copy, and unmapping [S4, unofficial].
*   **Steps:**
    1.  Map resource: Call `cudaGraphicsMapResources(1, &m_resource)` [S4, unofficial].
    2.  Get mapped array: Call `cudaGraphicsSubResourceGetMappedArray(&array, m_resource, 0, 0)` [S4, unofficial].
    3.  Configure copy: Set `srcPtr` from `make_cudaPitchedPtr(sourcePointer, width*sizeof(float), width, height)`, `dstArray` from mapped array, `extent` from `make_extent(width, height, depth)`, `kind` = `cudaMemcpyDeviceToDevice` [S4, unofficial].
    4.  Execute: Call `cudaMemcpy3D(&copy)` [S4, unofficial].
    5.  Unmap: Call `cudaGraphicsUnmapResources(1, &m_resource)` [S4, unofficial].
*   **Pitfalls:** Source pointer must not be null and resource must be registered; throws `std::logic_error` if either condition fails [S4, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Experiments tested datasets from 16 MB to 600 MB with block sizes of 4 to 128 threads per block [S1]. Squared thread blocks yield superior results over rectangular blocks due to better coalesced memory accesses [S1]. Larger datasets perform better with fewer threads per block, and vice versa [S1].
*   **Strengths:** Avoids copying the final image to a temporary device buffer and then to OpenGL, reducing latency and memory bandwidth usage for direct rendering [S3, unofficial].
*   **Limitations:** Requires CUDA and OpenGL interop support. Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Different Ray-Casting Algorithm Implementations for Volume Rendering, https://doi.org/10.35940/ijitee.g1011.0597s20, fetched 2026-10-24
[S2] PDF A Comparison of Optimal Scanline Voxelization Algorithms, https://liu.diva-portal.org/smash/get/diva2:1459330/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S3] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S4] pvasbob/HZL-fluidEffectsStudio, https://github.com/pvasbob/HZL-fluidEffectsStudio, fetched 2026-10-27 (unofficial)
