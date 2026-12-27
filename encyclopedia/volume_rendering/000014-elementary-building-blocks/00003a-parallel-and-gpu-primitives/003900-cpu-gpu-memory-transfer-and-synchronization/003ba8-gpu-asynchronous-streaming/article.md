# GPU Asynchronous Streaming

Also called: GPU Async - Implementation, GPU Asynchronous

## Overview
GPU Asynchronous Streaming is a technique for performing truly asynchronous data transfers between the CPU and GPU by utilizing separate OpenGL contexts for download and drawing threads [S1, unofficial]. It solves the bottleneck where the GPU blocks the main thread during data downloads by leveraging the GPU's Copy Engine (CE) to overlap compute, download, and readback operations [S1, unofficial]. It sets itself apart from standard PBO-based streaming by decoupling the download thread from the draw thread, allowing the driver to manage synchronization and scheduling independently [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A shared Device Context (`hDC`) handle, texture IDs, and Pixel Buffer Objects (PBOs) [S1, unofficial].
- Output: Asynchronous texture updates and rendered frames [S1, unofficial].

**Data Structures:**
- `HGLRC`: OpenGL Rendering Context handle [S1, unofficial].
- `hDC`: Windows Device Context handle [S1, unofficial].
- `texID`: Texture object identifier [S1, unofficial].
- `PBO`: Pixel Buffer Object used for data staging [S1, unofficial].

**Steps:**
1. **Context Creation**: Create two distinct OpenGL rendering contexts (`downloadRC` and `drawRC`) from the same Windows Device Context (`hDC`) using `wglCreateContext` [S1, unofficial].
2. **Resource Sharing**: Before any loading occurs, share resources (textures, buffers) between the two contexts using `wglShareLists(downloadRC, drawRC)` [S1, unofficial]. Note that the order of arguments matters [S1, unofficial].
3. **Thread Initialization**: Spawn a separate download thread from the main render thread [S1, unofficial].
4. **Main Draw Thread Loop**:
   - Make `drawRC` current using `wglMakeCurrent(hDC, drawRC)` [S1, unofficial].
   - Perform texture access and drawing commands [S1, unofficial].
   - The GPU's Copy Engine handles data transfers in the background if initiated from the download thread [S1, unofficial].
5. **Download Thread Loop**:
   - Make `downloadRC` current using `wglMakeCurrent(hDC, downloadRC)` [S1, unofficial].
   - Generate texture IDs if not already shared [S1, unofficial].
   - Perform PBO-based downloads (e.g., `glTexSubImage`) [S1, unofficial].
   - The driver manages synchronization between the contexts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations mapping to OS/GPU APIs
def get_current_device_context(): return "hDC_handle"
def create_opengl_context(device_context): return "HGLRC_handle"
def share_lists(ctx_a, ctx_b): pass  # Shares textures/buffers between contexts
def make_current(device_context, ctx): pass  # Sets context as active for thread
def generate_texture(): return "texID"
def start_thread(func): pass  # Spawns OS thread
def wait_for_done(): return False  # Blocks until frame/render loop finishes

# Initialization
hDC = get_current_device_context()
downloadRC = create_opengl_context(hDC)
drawRC = create_opengl_context(hDC)
share_lists(downloadRC, drawRC)  # Note: order matters

# Main Draw Thread
def main_draw_loop():
    while not wait_for_done():
        make_current(hDC, drawRC)
        # Texture access and drawing commands execute here
        # GPU Copy Engine overlaps this with background downloads

# Download Thread
def download_thread_func(lpParam):
    make_current(hDC, downloadRC)
    texID = generate_texture()
    while True:
        # PBO allocation and glTexSubImage download execute here
        # Driver manages synchronization between contexts
        pass
    return True

# Thread Start
start_thread(download_thread_func)
```

**Parameters:**
- `wglCreateContext`: API for context creation [S1, unofficial].
- `wglShareLists`: API for sharing lists [S1, unofficial].

**Edge Cases and Pitfalls:**
- The order of arguments in `wglShareLists` is critical [S1, unofficial].
- This method relies on the Fermi architecture's Copy Engine (CE) for true asynchronous behavior [S1, unofficial].
- Quadro cards with 2 CEs can overlap compute, download, and readback [S1, unofficial].

## Subtopics

### [Asynchronous Pipeline (Overlap)](10166-asynchronous-pipeline-overlap.md)
Asynchronous Pipeline (Overlap) is a pipelining strategy that overlaps SSD read/prefetch, host-to-device (H2D) staging, and GPU rendering/backpropagation to hide I/O latency. It solves the performance bottleneck of out-of-core volume rendering and training, where sequential execution of cache scanning, data fetching, and rendering drastically reduces frame rates and iteration speeds. It sets itself apart from sequential implementations by using multi-threading and asynchronous I/O to allow rendering to proceed while data is still being fetched from storage or the network.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Measured Performance**: Not given in the sources [S1, unofficial].
- **Scaling**: Not given in the sources [S1, unofficial].
- **Strengths**: Allows the GPU's Copy Engine to overlap compute, download, and readback operations, reducing draw bottlenecks [S1, unofficial].
- **Limitations**: Requires specific hardware support (Fermi architecture or later with CE) and multiple contexts [S1, unofficial].
- **When to use**: When using discrete GPUs with independent memory and PCIe, and when draw calls are bottlenecked by data transfer [S1, unofficial].

## Background
This technique was presented by NVIDIA at GTC 2009, highlighting the capabilities of the Fermi architecture's Copy Engine to enable truly asynchronous downloads via separate OpenGL contexts [S1, unofficial]. It is part of the NVIDIA Application Framework and is relevant for high-performance volume rendering and training where I/O latency is a critical bottleneck [S1, unofficial].

## Sources
[S1] PDF Slide 1, https://www.nvidia.com/content/GTC/documents/1102_GTC09.pdf, fetched 2026-10-29 (unofficial)
