# CUDA Volume Ray-Casting with Zero-Copy Interop

Also called: Raw C++ Ray-Marching kernel, Stochastic ray-marching with front-to-back alpha accumulation

## Overview
This method implements a high-performance volumetric visualization engine that executes a raw C++ ray-marching kernel in CUDA, achieving zero-copy latency by mapping OpenGL Pixel Buffer Objects (PBOs) directly into CUDA memory space via `cuda_gl_interop` [S1, unofficial]. It solves the performance bottleneck of CPU-GPU data transfer, allowing real-time interaction (135+ FPS on GTX 1650) without CPU/PCIe bus transfer [S1, unofficial]. Unlike standard tools that rely on CPU-based rendering or heavy libraries like VTK, this method bypasses the CPU entirely for the rendering path [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw binary volume data (`.raw`) loaded into Host RAM, then uploaded to a CUDA 3D Texture Object in VRAM. Rotation angles (`angleX`, `angleY`) and opacity threshold (`opc`) from the GUI.
*   **Output:** A `uchar4` array in device memory (`d_output`) representing the final image, written directly to an OpenGL PBO.

**Data Structures:**
*   **Volume Texture:** A `cudaTextureObject_t` created from a `cudaArray_t` containing the volume data. The data is sampled using hardware-accelerated trilinear interpolation [S1, unofficial].
*   **Output Buffer:** `uchar4` array (`d_output`) in device memory. Each element represents a pixel with 4 unsigned char components (RGBA) [S1, unofficial].
*   **Thread Configuration:** Block size is `dim3(16, 16)`. Grid size is calculated as `(width + 15) / 16` by `(height + 15) / 16` [S1, unofficial].

**Parameters:**
*   **Step size (`dt`):** Fixed at `1.0f / 256.0f` [S1, unofficial].
*   **Maximum ray distance (`t`):** Loop continues while `t < 4.0f` [S1, unofficial].
*   **Opacity threshold (`opc`):** Density values below this are not processed for color accumulation [S1, unofficial].
*   **Box Size (`boxSize`):** Dimensions of the volume data (e.g., 256x256x56) [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Load raw binary data into Host RAM. Upload to a CUDA 3D Texture Object in VRAM [S1, unofficial].
2.  **Synchronization:** The Qt Main Thread captures mouse events and updates rotation properties. Data is safely copied to the Render Thread via a `synchronize()` method which reads `rotationX()`, `rotationY()`, and `opcacity()` from the GUI item [S1, unofficial].
3.  **CUDA Execution:** The render thread locks the OpenGL PBO for CUDA access using `cudaGraphicsMapResources`, launches the `renderKernel`, and then unlocks it using `cudaGraphicsUnmapResources` [S1, unofficial].
4.  **OpenGL Presentation:** The PBO content is copied to an OpenGL 2D texture using `glTexSubImage2D` with `GL_PIXEL_UNPACK_BUFFER` bound, then a fullscreen quad is drawn using the texture [S1, unofficial].

**Kernel Logic (`renderKernel`):**

For each pixel `(x, y)`:

1.  **Ray Setup:** Normalize screen coordinates to `u, v` in `[-1, 1]`. Adjust `u` by aspect ratio: `u *= (float)width / (float)height`. Create ray origin at `(u, v, -2.0f)` and direction `(0, 0, 1)` [S1, unofficial].
2.  **Rotation Math:** Pre-calculate `cY = cosf(angleY)`, `sY = sinf(angleY)`, `cX = cosf(angleX)`, `sX = sinf(angleX)`.
    *   Apply Y-axis rotation to position `temp`:
        `p.x = temp.x * cY - temp.z * sY;`
        `p.z = temp.x * sY + temp.z * cY;`
    *   Apply X-axis rotation to position `p`:
        `p.y = temp.y * cX - temp.z * sX;`
        `p.z = temp.y * sX + temp.z * cX;` [S1, unofficial].
3.  **Coordinate Shift:** Add `center` (calculated as `boxSize * 0.5f`) to the rotated position `p` to get volume coordinates `pos` [S1, unofficial].
4.  **Boundary Check:** Sample density only if `pos.x`, `pos.y`, `pos.z` are within `[0, boxSize.x/y/z]` respectively [S1, unofficial].
5.  **Texture Sampling:** Normalize `pos` to `[0, 1]` range by dividing by `boxSize` components, then sample using `tex3D<float>(volumeTex, ...)`. Hardware trilinear interpolation is used [S1, unofficial].
6.  **Transfer Function (Human Head):**
    *   If `density > 0.6f`: color is `(1.0, 1.0, 1.0)` with alpha `density * 0.9f`.
    *   If `density > 0.3f`: color is `(0.8, 0.2, 0.2)` with alpha `density * 0.2f`.
    *   If `density > 0.15f`: color is `(1.0, 0.8, 0.6)` with alpha `density * 0.05f` [S1, unofficial].
7.  **Front-to-Back Alpha Accumulation:**
    *   If `pixColor.w > 0.0` and `density > opc`:
        *   Calculate `alpha = pixColor.w * 0.5f`.
        *   Calculate `visibility = 1.0f - accAlpha`.
        *   Update color: `accColor += pixColor * alpha * visibility`.
        *   Update alpha: `accAlpha += alpha * visibility` [S1, unofficial].
8.  **Early Exit:** The ray marching loop terminates if `accAlpha >= 0.99f` [S1, unofficial].
9.  **Output Clamping:** Final RGB values are clamped to `[0, 1]` using `fminf(accColor.x, 1.0f)` and scaled to `[0, 255]` for `uchar4` output. Alpha is hardcoded to 255 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
__global__ void renderKernel(uchar4* d_output, cudaTextureObject_t texObj, int width, int height, float angleX, float angleY, float opc, float3 boxSize) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Ray Setup
    float u = (2.0f * x / width) - 1.0f;
    float v = (2.0f * y / height) - 1.0f;
    u *= (float)width / (float)height; // Aspect ratio correction

    float3 rayOrigin = make_float3(u, v, -2.0f);
    float3 rayDir = make_float3(0.0f, 0.0f, 1.0f);

    // Rotation Matrices
    float cY = cosf(angleY);
    float sY = sinf(angleY);
    float cX = cosf(angleX);
    float sX = sinf(angleX);

    // Accumulators
    float3 accColor = make_float3(0.0f, 0.0f, 0.0f);
    float accAlpha = 0.0f;

    // Ray Marching
    float t = 0.0f;
    float dt = 1.0f / 256.0f;
    float maxDist = 4.0f;

    while (t < maxDist) {
        if (accAlpha >= 0.99f) break; // Early Exit

        // Current position in world space
        float3 pos = rayOrigin + rayDir * t;

        // Apply Rotation to Position
        float3 temp = pos;
        float3 p;
        p.x = temp.x * cY - temp.z * sY;
        p.z = temp.x * sY + temp.z * cY;
        p.y = temp.y * cX - temp.z * sX;
        p.z = temp.y * sX + temp.z * cX;

        // Coordinate Shift
        float3 center = make_float3(boxSize.x * 0.5f, boxSize.y * 0.5f, boxSize.z * 0.5f);
        float3 volumePos = p + center;

        // Boundary Check
        if (volumePos.x < 0.0f || volumePos.x >= boxSize.x ||
            volumePos.y < 0.0f || volumePos.y >= boxSize.y ||
            volumePos.z < 0.0f || volumePos.z >= boxSize.z) {
            t += dt;
            continue;
        }

        // Texture Sampling
        float3 normPos = make_float3(volumePos.x / boxSize.x, volumePos.y / boxSize.y, volumePos.z / boxSize.z);
        float density = tex3D<float>(texObj, normPos.x, normPos.y, normPos.z);

        // Transfer Function
        float3 pixColor;
        float pixAlpha;

        if (density > 0.6f) {
            pixColor = make_float3(1.0f, 1.0f, 1.0f);
            pixAlpha = density * 0.9f;
        } else if (density > 0.3f) {
            pixColor = make_float3(0.8f, 0.2f, 0.2f);
            pixAlpha = density * 0.2f;
        } else if (density > 0.15f) {
            pixColor = make_float3(1.0f, 0.8f, 0.6f);
            pixAlpha = density * 0.05f;
        } else {
            t += dt;
            continue;
        }

        // Front-to-Back Accumulation
        if (pixAlpha > 0.0f && density > opc) {
            float alpha = pixAlpha * 0.5f;
            float visibility = 1.0f - accAlpha;
            accColor += pixColor * alpha * visibility;
            accAlpha += alpha * visibility;
        }

        t += dt;
    }

    // Output Clamping
    int idx = y * width + x;
    d_output[idx].x = min((int)(accColor.x * 255.0f), 255);
    d_output[idx].y = min((int)(accColor.y * 255.0f), 255);
    d_output[idx].z = min((int)(accColor.z * 255.0f), 255);
    d_output[idx].w = 255; // Hardcoded Alpha
}
```

**Edge Cases and Pitfalls:**
*   **Aspect Ratio Distortion:** Without correction, non-cubic datasets or non-square windows cause visual stretching. The code corrects this by scaling the `u`-coordinate by the aspect ratio `width / height` [S1, unofficial].
*   **Upside-down Rendering:** OpenGL renders upside-down relative to QML coordinates. The `VolumeItem` constructor calls `setMirrorVertically(true)` to fix this [S1, unofficial].

## Operating characteristics
*   **Performance:** Achieves 135+ FPS on consumer-grade hardware (GTX 1650) [S1, unofficial].
*   **Memory:** Uses zero-copy architecture, bypassing the CPU and PCIe bus completely by using `cuda_gl_interop` to write directly to the OpenGL framebuffer [S1, unofficial].
*   **Strengths:** Real-time interaction, low latency, simple implementation without heavy libraries [S1, unofficial].
*   **Limitations:** Hardcoded transfer functions for specific datasets (Human Head, Lobster), limited to specific hardware (NVIDIA CUDA) [S1, unofficial].
*   **When to use:** Real-time volumetric visualization where performance is critical and the dataset is relatively small (e.g., medical scans, small simulations) [S1, unofficial].
*   **When not to use:** Large-scale datasets requiring out-of-core rendering, or when cross-platform compatibility is required [S1, unofficial].

## Background
This method was implemented in a Qt 6.8 application with C++17 and CUDA 12.x, targeting Windows with MSVC 2022 [S1, unofficial]. It is part of a project designed to bridge the gap between compute (CUDA) and interface (Qt 6) [S1, unofficial]. The project uses a Producer-Consumer model between the CPU and GPU, decoupling the Rendering Thread from the Main GUI Thread using `QQuickFramebufferObject` for a responsive, lock-free UI [S1, unofficial].

## Sources
[S1] CUDA Volume Ray-Caster - GitHub, https://github.com/MoustafaMahmoud287/CudaVolumeRenderer/, fetched 2026-11-16 (unofficial)
