# CUDA-OpenGL Interop Buffer Management

Also called: CUDA/GL interop setup, PBO/Texture/FBO resource mapping

## Overview
Manages shared resources between CUDA and OpenGL using Pixel Buffer Objects (PBOs), textures, and Framebuffer Objects (FBOs) to enable zero-copy data exchange and avoid redundant host-device transfers [S1, unofficial].

## How it works
The method manages the lifecycle of OpenGL resources registered with the CUDA context [S1, unofficial]. It relies on global state variables to track the mapping between OpenGL identifiers and CUDA interop handles [S1, unofficial].

**Inputs and Outputs**
- **Inputs**: OpenGL resource handles (e.g., `GLuint` for PBOs, Textures, FBOs); CUDA context [S1, unofficial].
- **Outputs**: Mapped CUDA resources (`struct cudaGraphicsResource*`) ready for kernel access; unmapped resources ready for OpenGL rendering [S1, unofficial].

**Data Structures**
Global state groups OpenGL identifiers (`GLuint`) and CUDA interop handles (`struct cudaGraphicsResource*`) in parallel arrays or variables [S1, unofficial].
- `fbo_targets[]`: A static `GLenum` array of size 4 specifying FBO attachment points for multi-pass rendering, containing `GL_COLOR_ATTACHMENT0_EXT` through `GL_COLOR_ATTACHMENT3_EXT` [S1, unofficial].

**Steps**
1. **Registration**: After allocating the OpenGL resource (PBO, Texture, or FBO), register it with the CUDA graphics interop subsystem to create `struct cudaGraphicsResource*` handles [S1, unofficial].
2. **Mapping**: Before any CUDA kernel accesses the resource, map the resource to the CUDA context using `cudaGraphicsMapResources` [S1, unofficial].
3. **Kernel Execution**: Launch CUDA kernels to process the data [S1, unofficial].
4. **Unmapping**: After CUDA processing completes and before OpenGL attempts to read or render from the resource, unmap the resource to release the CUDA lock [S1, unofficial].
5. **Rendering**: OpenGL accesses the resource [S1, unofficial].

**Pitfalls**
- Failing to unmap CUDA resources before OpenGL access (or vice versa) causes deadlocks or invalid memory access [S1, unofficial].
- Resource mapping must be synchronized with the rendering pipeline to ensure correct ordering of operations [S1, unofficial].

## Subtopics

### FrameBuffer RGB Buffer Management
Manages a specific RGB color buffer (`m_rgb`) for CPU/GPU synchronization using dirty flags [S2, unofficial].

**Layout**
- `m_rgb`: A device CUDA tensor of shape `(H, W, 3)` and dtype `float32` storing the rendered color buffer [S2, unofficial].
- `m_rgb_rw_cpu`: A contiguous CPU tensor copy of `m_rgb`, used for CPU-side read/write access [S2, unofficial].
- `m_rgb_rw_gpu`: A contiguous writable GPU tensor copy of `m_rgb`, used for GPU-side read/write access [S2, unofficial].

**Steps**
- **On Resize**: Allocate `m_rgb` initialized to zeros and mark `m_dirty_cpu` and `m_dirty_gpu` flags true [S2, unofficial].
- **On CPU Access Request**: If `m_dirty_cpu` is true, copy the GPU tensor to a contiguous CPU tensor and clear the flag [S2, unofficial].
- **On GPU Access Request**: If `m_dirty_gpu` is true, clone the GPU tensor to a writable GPU tensor and clear the flag [S2, unofficial].

**Parameters**
- `m_dirty_cpu`: Boolean flag indicating whether the CPU tensor copy is stale [S2, unofficial].
- `m_dirty_gpu`: Boolean flag indicating whether the GPU writable tensor copy is stale [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Requires storage for both OpenGL and CUDA handles [S1, unofficial]. The RGB variant requires additional memory for CPU and writable GPU copies [S2, unofficial].
- **Strengths**: Zero-copy data exchange between CUDA and OpenGL; avoids redundant host-device transfers [S1, unofficial].
- **Limitations**: Strict synchronization requirements; failing to unmap resources causes deadlocks or invalid memory access [S1, unofficial].
- **When to use**: When zero-copy data exchange between CUDA and OpenGL is required [S1, unofficial].
- **When not to use**: Not given in the sources.

## Background
Defined in `fourierVolumeRenderer.h` for the FVR project, this method is part of the CUDA-OpenGL integration strategy for volume rendering [S1, unofficial]. It builds on the general principles of CUDA-OpenGL Buffer Interoperability [G].

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)
[S2] DBauer15/gscache, https://github.com/DBauer15/gscache, fetched 2026-10-26 (unofficial)
