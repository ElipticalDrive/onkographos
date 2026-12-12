# GPU Buffer Upload via Transfer Buffer

Also called: CPU Asynchronous Streaming with PBOs, CPU Asynchronous streaming, PBO Implementation, SDL_MapGPUTransferBuffer Upload, WebGPU Transfer Buffer Upload

## Overview
This method performs asynchronous data transfer from CPU to GPU memory using Pixel Buffer Objects (PBOs) with ping-pong buffering to overlap data download with rendering [S2, unofficial]. It solves the problem of CPU blocking during volume texture updates on discrete GPUs with independent memory connected via PCIe [S2, unofficial]. Unlike synchronous streaming, this approach allows the CPU to prepare the next frame's data while the GPU renders the current frame, significantly improving throughput [S2, unofficial]. It differs from [GPU Asynchronous Streaming](9054-gpu-asynchronous-streaming.md) by relying on OpenGL PBOs and driver-managed synchronization rather than dedicated copy engines or separate contexts, and from [Host-Device Memory Transfer with Events](14603-host-device-memory-transfer-with-events.md) by using double-buffered PBOs instead of explicit event-based completion signals.

## How it works
**Inputs:** Source volume data array `m_pVolume` (array of pointers to voxel data), volume dimensions `dimx`, `dimy`, `dimz`, number of timesteps `numTimesteps`.
**Outputs:** Updated 3D texture `texID` on the GPU.

**Data Structures:**
1.  **GPU Storage Buffer:** A buffer with usage `GRAPHICS_STORAGE_READ` (or equivalent) matching the volume size [S1, unofficial].
2.  **Transfer Buffer:** A GPU buffer with usage `UPLOAD` and size `dimx * dimy * dimz * sizeof(GLubyte)` [S1, unofficial].
3.  **PBOs:** Two Pixel Buffer Objects (`PBO0`, `PBO1`) allocated via `glGenBuffersARB` [S2, unofficial]. Each is bound, allocated with `glBufferDataARB` using usage `GL_STREAM_DRAW_ARB`, and unbound [S2, unofficial].
4.  **State Variables:**
    *   `m_curTimeStep`: Integer, initialized to 0, incremented modulo `numTimesteps` [S2, unofficial].
    *   `curPBO`: Integer, initialized to 0, toggles between 0 and 1 [S2, unofficial].

**Steps:**

1.  **Initialization:**
    *   Create the GPU storage buffer and the transfer buffer [S1, unofficial].
    *   Allocate two PBOs. For each PBO ID `i` in `{0, 1}`:
        *   Bind `GL_PIXEL_UNPACK_BUFFER_ARB` to `PBOIds[i]` [S2, unofficial].
        *   Call `glBufferDataARB(GL_PIXEL_UNPACK_BUFFER_ARB, dimx*dimy*dimz*sizeof(GLubyte), 0, GL_STREAM_DRAW_ARB)` [S2, unofficial].
        *   Unbind the buffer [S2, unofficial].

2.  **Per-Frame Upload Loop:**
    *   **Prepare Next Data (CPU Side):**
        *   Increment `m_curTimeStep`: `m_curTimeStep = (m_curTimeStep + 1) % numTimesteps` [S2, unofficial].
        *   Map the transfer buffer to host memory using `SDL_MapGPUTransferBuffer` (or equivalent mapping function) [S1, unofficial].
        *   Copy source data into the mapped memory: `std::memcpy(mapped_ptr, m_pVolume[m_curTimeStep], dimx*dimy*dimz)` [S1, unofficial].
        *   Unmap the transfer buffer [S1, unofficial].
    *   **Issue Upload Command (Command Buffer):**
        *   Acquire a command buffer and begin a copy pass [S1, unofficial].
        *   Define source location on the transfer buffer and destination region on the storage buffer [S1, unofficial].
        *   Issue the upload command (e.g., `glCopyBufferSubData` or equivalent) [S1, unofficial].
        *   End the copy pass [S1, unofficial].
    *   **Submit and Release:**
        *   Submit the command buffer [S1, unofficial].
        *   Release the transfer buffer [S1, unofficial].
    *   **Texture Update (PBO Ping-Pong):**
        *   Bind the 3D texture `texID` [S2, unofficial].
        *   Bind the *current* PBO (`PBOIds[curPBO]`) as `GL_PIXEL_UNPACK_BUFFER_ARB` [S2, unofficial].
        *   Call `glTexSubImage3D` with a NULL pointer offset to copy pixels from the PBO to the texture:
            $$ \text{glTexSubImage3D}(\text{GL\_TEXTURE\_3D}, 0, 0, 0, 0, \text{dimx}, \text{dimy}, \text{dimz}, \text{GL\_LUMINANCE}, \text{GL\_UNSIGNED\_BYTE}, 0) $$
            [S2, unofficial].
        *   Bind the *next* PBO (`PBOIds[1-curPBO]`) [S2, unofficial].
        *   Prevent synchronization issues by reallocating the next PBO's memory with size 0:
            $$ \text{glBufferDataARB}(\text{GL\_PIXEL\_UNPACK\_BUFFER\_ARB}, 0, 0, \text{GL\_STREAM\_DRAW\_ARB}) $$
            [S2, unofficial].
        *   Map the next PBO for writing: `ptr = glMapBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, GL_WRITE_ONLY_ARB)` [S2, unofficial].
        *   Copy the *current* timestep's data (which was just uploaded to the transfer buffer/storage buffer, but here the source is `m_pVolume[m_curTimeStep]` in the PBO implementation variant) into the mapped pointer: `memcpy(ptr, m_pVolume[m_curTimeStep], dimx*dimy*dimz)` [S2, unofficial].
        *   Unmap the next PBO [S2, unofficial].
        *   Unbind PBOs [S2, unofficial].
        *   Toggle `curPBO`: `curPBO = 1 - curPBO` [S2, unofficial].
    *   **Render:**
        *   Call drawing code using the updated texture [S2, unofficial].

**Parameters:**
*   Buffer usage: `GL_STREAM_DRAW_ARB` [S2, unofficial].
*   Map access: `GL_WRITE_ONLY_ARB` [S2, unofficial].
*   Texture format: `GL_LUMINANCE`, `GL_UNSIGNED_BYTE` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Synchronization:** The `glBufferDataARB` with size 0 on the next PBO prevents GPU from accessing stale data while the CPU is writing, avoiding sync issues if the GPU is still working with the previous data [S2, unofficial].
*   **Data Format:** Data must be in GPU native format (e.g., `GL_LUMINANCE`, `GL_UNSIGNED_BYTE`) [S2, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Ensure `dimx`, `dimy`, `dimz` match the allocated buffer sizes exactly [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Initialization
numTimesteps = len(m_pVolume)
dimx, dimy, dimz = volume_dimensions
texID = create_3d_texture()
storage_buffer = create_buffer(usage=GRAPHICS_STORAGE_READ, size=dimx*dimy*dimz)
transfer_buffer = create_buffer(usage=UPLOAD, size=dimx*dimy*dimz)

# Allocate 2 PBOs
PBOIds = glGenBuffersARB(2)
for i in [0, 1]:
    glBindBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, PBOIds[i])
    glBufferDataARB(GL_PIXEL_UNPACK_BUFFER_ARB, dimx*dimy*dimz*sizeof(GLubyte), 0, GL_STREAM_DRAW_ARB)
    glBindBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, 0)

m_curTimeStep = 0
curPBO = 0

# Per-frame loop
while rendering:
    # 1. Prepare Next Data (CPU Side)
    m_curTimeStep = (m_curTimeStep + 1) % numTimesteps
    
    # Map transfer buffer and copy data
    mapped_ptr = SDL_MapGPUTransferBuffer(transfer_buffer)
    std::memcpy(mapped_ptr, m_pVolume[m_curTimeStep], dimx*dimy*dimz)
    SDL_UnmapGPUTransferBuffer(transfer_buffer)
    
    # 2. Issue Upload Command (Command Buffer)
    command_buffer = acquire_command_buffer()
    begin_copy_pass(command_buffer)
    # Define source (transfer_buffer) and destination (storage_buffer)
    # Issue upload command (e.g., glCopyBufferSubData)
    end_copy_pass(command_buffer)
    submit_command_buffer(command_buffer)
    release_transfer_buffer(transfer_buffer)
    
    # 3. Texture Update (PBO Ping-Pong)
    glBindTexture(GL_TEXTURE_3D, texID)
    
    # Bind current PBO and copy to texture
    glBindBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, PBOIds[curPBO])
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, dimx, dimy, dimz, GL_LUMINANCE, GL_UNSIGNED_BYTE, 0)
    
    # Bind next PBO
    nextPBO = 1 - curPBO
    glBindBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, PBOIds[nextPBO])
    
    # Prevent sync issues by reallocating next PBO with size 0
    glBufferDataARB(GL_PIXEL_UNPACK_BUFFER_ARB, 0, 0, GL_STREAM_DRAW_ARB)
    
    # Map next PBO and copy data
    ptr = glMapBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, GL_WRITE_ONLY_ARB)
    assert(ptr is not None)
    std::memcpy(ptr, m_pVolume[m_curTimeStep], dimx*dimy*dimz)
    glUnmapBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB)
    
    # Unbind PBOs and toggle
    glBindBufferARB(GL_PIXEL_UNPACK_BUFFER_ARB, 0)
    curPBO = nextPBO
    
    # 4. Render
    call_drawing_code()
```

## Subtopics

### GPU Initialization and Data Transfer Overhead
Data is transferred from CPU memory to GPU memory during initialization; transferring image fragments back to CPU memory has negligible cost [S3]. The upfront GPU initialization cost makes hybrid/CUDA less competitive than hybrid/pthreads or hybrid/OpenMP if only a single volume rendering is computed, as the cost cannot be amortized [S3]. Hybrid/CUDA initialization (GPU device init + CPU-to-GPU data transfer via PCI-Express) takes up to 2.53 seconds per node [S3].

## Operating characteristics
*   **Time Complexity:** Overlaps data download with rendering, avoiding CPU blocking [S2, unofficial].
*   **Memory Complexity:** Requires storage for two PBOs and one transfer buffer, in addition to the GPU storage buffer and texture [S2, unofficial].
*   **Measured Performance:** Hybrid/CUDA initialization (GPU device init + CPU-to-GPU data transfer via PCI-Express) takes up to 2.53 seconds per node [S3].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Non-CPU-blocking transfer using PBOs; ping-pong PBOs for optimal throughput; allows overlap of download and rendering [S2, unofficial].
*   **Limitations:** Data must be in GPU native format [S2, unofficial]. Compared to GPU Asynchronous Streaming, PBOs may block the GPU if not managed carefully, as data download is on the same thread as draw in some implementations [S2, unofficial].
*   **When to use:** When discrete GPUs with independent memory are used, and CPU blocking is a bottleneck [S2, unofficial].
*   **When not to use:** When only a single volume rendering is computed, due to high initialization overhead [S3].

## Background
This method originates from NVIDIA's OpenGL optimization techniques for volume rendering, specifically using Pixel Buffer Objects (PBOs) for asynchronous streaming [S2, unofficial]. It is part of the broader family of CPU-GPU memory transfer and synchronization methods [S2, unofficial]. The technique was presented at GTC 2009 [S2, unofficial].

## Sources
[S1] Linirby/HelloVoxel, https://github.com/Linirby/HelloVoxel, fetched 2026-10-27 (unofficial)
[S2] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
[S3] Hybrid Parallelism for Volume Rendering on Large, Multi- and Many-core Systems, https://digital.library.unt.edu/ark:/67531/metadc840908/?q=out-of-core volume rendering, fetched 2026-10-28
