# CUDA Ray-Axis-Frustum (RAF) Raycasting

Also called: Raycasting with CUDA Ray-Axis-Frustum (RAF), Volume Raycasting via Render Access Framework (RAF) (VolRenRaycastRAF)

## Overview
A volume rendering technique using the Render Access Framework (RAF) which divides the ray into layers, using a 1D transfer function texture and pre-integration to optimize ray marching [S1, unofficial]. It is implemented via CUDA, using Ray-Axis-Frustum (RAF) traversal, with output stored in Pixel Buffer Objects (PBOs) [S1, unofficial]. It builds on [CUDA GPU Implementation](13016-cuda-gpu-implementation.md) [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume data (dimensions $W, H, D$ and CUDA array `volArr`), Transfer Function (1D texture `tfTex` and CUDA array `tfArr`), camera matrices (model `mPtr`, view-model `mvPtr`, projection matrix for near/far calculation), rendering parameters (`layers`, `stepsize`, `preintegrate`, `tfFilter`), and output buffers (`rafPBO`, `depPBO`) [S1, unofficial].
*   **Outputs:** Accumulated color/opacity in `rafPBO` and depth in `depPBO` [S1, unofficial].

**Data Structures:**
1.  **Transfer Function Texture:** 1D OpenGL texture (`QOpenGLTexture::Target1D`) with format `RGBA32F`, size $N_{colors} \times 1$, wrap mode `ClampToEdge`, min/mag filters set to `Linear` or `Nearest` based on colormap filter [S1, unofficial].
2.  **Transfer Function CUDA Array:** Manually created `cudaArray` with channel description 32-bit float RGBA (32,32,32,32, `cudaChannelFormatKindFloat`), width $N_{colors}$, height 1. Data copied from host buffer `colormap->bufPtr()` with size `colormap->nBytes()` [S1, unofficial].
3.  **Output PBOs:** Two Pixel Unpack Buffers (`rafPBO` and `depPBO`) allocated with size $W \times H \times L \times \text{sizeof(float)}$, where $L$ is the number of layers. Registered with CUDA using `cudaGraphicsGLRegisterBuffer` with flag `cudaGraphicsMapFlagsWriteDiscard` [S1, unofficial].
4.  **Bin Dividers:** Vector `binDivs` of size $L+1$, where `binDivs[0]=0`, `binDivs[L]=1`, and intermediate values are $i/L$ for $i \in [1, L-1]$ [S1, unofficial].

**Steps:**
1.  **Update Colormap Resources:** If TF texture dimensions change or texture is null, recreate the 1D texture. Update CUDA array by freeing old array, allocating new one, and copying data. Recreate output PBOs (`rafPBO`, `depPBO`) if layer count changes [S1, unofficial].
2.  **Register OpenGL Textures:** Register OpenGL textures for entry and exit points with CUDA Graphics Interop (`cudaGraphicsGLRegisterImage`) with read-only flag [S1, unofficial].
3.  **Map CUDA Resources:** Map CUDA resources for entry, exit, RAF, depth, and volume data [S1, unofficial].
4.  **Get Mapped Pointers:** Get mapped arrays/pointers for entry, exit, volume (`cudaArray`) and RAF/depth (`float` pointers) [S1, unofficial].
5.  **Copy Matrices:** Copy model matrix (16 floats) and view-model matrix (16 floats) from host to device [S1, unofficial].
6.  **Calculate Clipping Planes:** Calculate near and far clipping planes from the projection matrix column 2 and 3:
    $$ a = \text{matProj}().column(2)[2] $$
    $$ b = \text{matProj}().column(3)[2] $$
    $$ \text{near} = \frac{b}{a - 1} $$
    $$ \text{far} = \frac{b}{a + 1} $$
    [S1, unofficial].
7.  **Create Bin Dividers:** Create `binDivs` vector of size `layers+1`, with `binDivs[0]=0`, `binDivs[layers]=1`, and intermediate values $i/\text{layers}$ [S1, unofficial].
8.  **Launch Kernel:** Call `rafcast` kernel with volume dimensions, volume array, transfer function texture width, stepsize, filter mode, preintegrate flag, transfer function array, scalar range, output dimensions, entry/exit arrays, layers, binDivs, RAF pointer, model matrix, view-model matrix, near, far, and depth pointer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rafcast_setup_and_launch(volume_w, volume_h, volume_d, vol_arr, tf_tex_width, stepsize, tf_filter, preintegrate, tf_arr, scalar_min, scalar_max, tex_width, tex_height, entry_arr, exit_arr, layers, bin_divs, raf_ptr, m_ptr, mv_ptr, near, far, dep_ptr):
    # 1. Update Colormap Resources
    if tf_tex_width_changed or tf_tex is None:
        recreate_1d_texture()
        cudaFreeArray(tf_arr)
        cudaMallocArray(tf_arr, channel_desc=(32, 32, 32, 32), width=tf_tex_width, height=1)
        cudaMemcpyToArray(tf_arr, 0, 0, colormap_buf_ptr, colormap_n_bytes, cudaMemcpyHostToDevice)
    if layers != current_layers:
        glDeleteBuffers(1, [rafPBO, depPBO])
        glGenBuffers(1, rafPBO)
        glGenBuffers(1, depPBO)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, rafPBO)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, tex_width * tex_height * layers * 4, None, GL_DYNAMIC_DRAW)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, depPBO)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, tex_width * tex_height * layers * 4, None, GL_DYNAMIC_DRAW)

    # 2. Register OpenGL textures for entry and exit points
    cudaGraphicsGLRegisterImage(entry_tex, cudaTextureType1D, cudaGraphicsMapFlagsReadOnly)
    cudaGraphicsGLRegisterImage(exit_tex, cudaTextureType1D, cudaGraphicsMapFlagsReadOnly)

    # 3. Map CUDA resources
    cudaGraphicsMapResources(1, entry_arr, 0)
    cudaGraphicsMapResources(1, exit_arr, 0)
    cudaGraphicsMapResources(1, vol_arr, 0)
    cudaGraphicsMapResources(1, raf_ptr, 0)
    cudaGraphicsMapResources(1, depth_ptr, 0)

    # 4. Get mapped pointers
    cudaGraphicsResourceGetMappedPointer(entry_ptr, entry_arr)
    cudaGraphicsResourceGetMappedPointer(exit_ptr, exit_arr)
    cudaGraphicsResourceGetMappedPointer(volume_ptr, vol_arr)
    cudaGraphicsResourceGetMappedPointer(raf_ptr_out, raf_ptr)
    cudaGraphicsResourceGetMappedPointer(depth_ptr_out, depth_ptr)

    # 5. Copy matrices
    # Copy model matrix (16 floats) and view-model matrix (16 floats) from host to device (Not given in the sources.)
    cudaMemcpy(m_ptr, host_model_matrix, 16 * 4, cudaMemcpyHostToDevice)
    cudaMemcpy(mv_ptr, host_view_model_matrix, 16 * 4, cudaMemcpyHostToDevice)

    # 6. Calculate clipping planes
    a = projection_matrix[2][2]
    b = projection_matrix[3][2]
    near = b / (a - 1.0)
    far = b / (a + 1.0)

    # 7. Create bin dividers
    bin_divs = [0.0] * (layers + 1)
    for i in range(1, layers):
        bin_divs[i] = i / layers
    bin_divs[layers] = 1.0

    # 8. Launch kernel
    # Launch kernel with grid and block dimensions (Not given in the sources.)
    rafcast_kernel<<<grid, block>>>(
        volume_w, volume_h, volume_d, volume_ptr,
        tf_tex_width, stepsize, tf_filter, preintegrate, tf_arr,
        scalar_min, scalar_max,
        tex_width, tex_height, entry_ptr, exit_ptr,
        layers, bin_divs, raf_ptr_out,
        m_ptr, mv_ptr, near, far, depth_ptr_out
    )
```

**Parameters:**
*   **Layers:** Number of RAF layers, calculated as $\min(\text{colormap}.\text{nColors}(), \text{maxLayers})$. Default initial value is 8 if layers != newLayers [S1, unofficial].
*   **stepsize:** Default value 0.01f [S1, unofficial].
*   **preintegrate:** Boolean flag, default true [S1, unofficial].
*   **tfFilter:** Transfer function filter mode, default `IColormap::Filter_Linear` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   OpenGL 1D textures cannot be directly registered with CUDA graphics interop, so a `cudaArray` is created manually and populated with data from the colormap buffer [S1, unofficial].
*   If `tfFilter` is not `Filter_Linear` or `Filter_Nearest`, an assertion fails [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Output PBOs require $W \times H \times L \times \text{sizeof(float)}$ memory. Transfer function CUDA array requires $N_{colors} \times 4 \times \text{sizeof(float)}$ memory [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Optimizes ray marching using pre-integration and RAF layer division. Efficient use of CUDA Graphics Interop for shared resources [S1, unofficial].
*   **Limitations:** Limited to specific transfer function filter modes (`Linear` or `Nearest`). Requires manual management of CUDA arrays for 1D textures due to OpenGL interop limitations [S1, unofficial].
*   **When to use:** When using the Render Access Framework (RAF) and needing optimized ray marching with pre-integration on CUDA [S1, unofficial].
*   **When not to use:** When transfer function filtering requires modes other than Linear or Nearest, or when OpenGL/CUDA interop is not available [S1, unofficial].

## Background
The method is implemented in the `VolRen` repository [S1, unofficial]. It specifically implements the Ray-Axis-Frustum (RAF) traversal strategy within a CUDA environment, leveraging the Render Access Framework for resource management [S1, unofficial].

## Sources
[S1] chrisyeshi/VolRen, https://github.com/chrisyeshi/VolRen, fetched 2026-12-26 (unofficial)
