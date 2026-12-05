# Data Loading and Texture Binding

Also called: CUDA 3D Array and Texture Binding, GPU Texture Loading, Volume Data Loading to GPU, cudaLoadVolume

## Overview
This method transfers volumetric scalar field data and transfer function parameters from host memory to the GPU, creating a 3D CUDA array and binding it to a texture object for efficient GPU-side sampling [S1, unofficial][S2, unofficial]. It differs from sibling methods by focusing specifically on the initialization phase of volume rendering: preparing the raw voxel data and associated metadata for subsequent ray-marching or slicing kernels, rather than performing the rendering itself [S1, unofficial][S2, unofficial]. It builds on [GPU Texture Loading](2473-gpu-texture-loading.md) by providing the concrete CUDA API calls required to populate the 3D texture storage [S2, unofficial].

## How it works
**Inputs:**
- Host pointer to volumetric data (`texels` in [S1, unofficial] or `data` in [S2, unofficial]).
- Volume dimensions (`dims` in [S1, unofficial] or `dim` in [S2, unofficial]), typically a `cudaExtent` struct containing `x`, `y`, `z` [S1, unofficial][S2, unofficial].
- Data type (e.g., `unsigned char` in [S1, unofficial] or `ushort` in [S2, unofficial]).
- Transfer function data (e.g., 1024 floats) [S1, unofficial].

**Outputs:**
- Device-side 3D CUDA array (`devVolume` in [S1, unofficial] or `dataArray` in [S2, unofficial]).
- Bound texture reference/object (`texVolume` in [S1, unofficial] or `dataTex` in [S2, unofficial]).
- Device-side transfer function array (`devTransfer`) [S1, unofficial].

**Data Structures:**
- `cudaChannelFormatDesc`: Describes the channel format (e.g., 8-bit unsigned integer or 16-bit unsigned integer) [S1, unofficial][S2, unofficial].
- `cudaExtent`: Defines the 3D extent with fields `width` (x), `height` (y), `depth` (z) [S1, unofficial][S2, unofficial].
- `cudaMemcpy3DParms`: Structure for 3D memory copy parameters, including source pitched pointer, destination array, extent, and copy kind [S1, unofficial][S2, unofficial].
- Texture parameters: `normalized` (boolean), `filterMode` (linear), `addressMode` (clamp for x, y, z) [S1, unofficial][S2, unofficial].

**Parameters:**
- Transfer function size: 1024 floats [S1, unofficial].
- Typical data types: `unsigned char` or `ushort` [S1, unofficial][S2, unofficial].

**Steps:**
1. **Channel Description:** Create a channel descriptor matching the input data type. For `unsigned char`, use `cudaCreateChannelDesc<unsigned char>()` [S1, unofficial]. For `ushort`, use `cudaCreateChannelDesc<ushort>()` [S2, unofficial].
2. **Dimension Transfer:** Copy volume dimensions to a device symbol if required by the kernel interface [S2, unofficial].
3. **Memory Allocation:** Allocate a 3D CUDA array using `cudaMalloc3DArray`. The extent is defined by the volume dimensions [S1, unofficial][S2, unofficial].
4. **Copy Parameters Setup:** Configure a `cudaMemcpy3DParms` structure:
   - `srcPtr`: A pitched pointer to the host data. The pitch is calculated as `pitch = width * sizeof(element_type)` [S2, unofficial].
   - `dstArray`: The allocated 3D CUDA array [S1, unofficial][S2, unofficial].
   - `extent`: The volume dimensions [S1, unofficial][S2, unofficial].
   - `kind`: `cudaMemcpyHostToDevice` [S1, unofficial][S2, unofficial].
5. **Execute Copy:** Call `cudaMemcpy3D` with the configured parameters [S1, unofficial][S2, unofficial].
6. **Texture Parameters:** Set texture sampling parameters:
   - Filter mode: `cudaFilterModeLinear` [S1, unofficial][S2, unofficial].
   - Address mode: `cudaAddressModeClamp` for x, y, and z axes [S1, unofficial][S2, unofficial].
   - Normalized coordinates: Set to `true` in [S1, unofficial], `false` in [S2, unofficial]. This discrepancy should be resolved based on whether the kernel expects normalized [0,1] or raw coordinate access [S1, unofficial][S2, unofficial].
7. **Bind Texture:** Bind the 3D array to the texture reference/object using `cudaBindTextureToArray`, passing the channel descriptor [S1, unofficial][S2, unofficial].
8. **Transfer Function Loading:** Allocate device memory for the transfer function (e.g., 1024 floats) and copy host transfer function data to it [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# CUDA API wrappers (self-contained for implementation)
def cuda_create_channel_desc(bits, type_name):
    return {'bits': bits, 'type': type_name}

def cuda_make_extent(x, y, z):
    return {'width': x, 'height': y, 'depth': z}

def cuda_malloc_3d_array(desc, extent):
    return {'type': '3d_array', 'desc': desc, 'extent': extent}

def cuda_make_pitched_ptr(data, pitch, xsize, ysize):
    return {'ptr': data, 'pitch': pitch, 'xsize': xsize, 'ysize': ysize}

def cuda_make_3d_copy_params():
    return {'srcPtr': None, 'dstArray': None, 'extent': None, 'kind': None}

def cuda_copy_3d(params):
    pass  # Simulates cudaMemcpy3D

def cuda_create_texture_reference():
    return {'normalized': False, 'filterMode': None, 'addressMode': [None, None, None]}

def cuda_bind_texture_to_array(tex, array, desc):
    pass  # Simulates cudaBindTextureToArray

def cuda_malloc(size):
    return {'type': 'device_ptr', 'size': size}

def cuda_memcpy(dst, src, size, kind):
    pass  # Simulates cudaMemcpy

cudaMemcpyHostToDevice = 'host_to_device'
cudaFilterModeLinear = 'linear'
cudaAddressModeClamp = 'clamp'

def load_volume_and_bind(host_data, dims, data_type, transfer_func_data):
    # 1. Channel Description
    if data_type == 'uchar':
        channel_desc = cuda_create_channel_desc(8, 'unsigned char')
    elif data_type == 'ushort':
        channel_desc = cuda_create_channel_desc(16, 'unsigned short')
    else:
        raise ValueError("Unsupported data type")

    # 2. Dimension Transfer
    # Copy dims to device symbol if required by kernel interface [S2, unofficial]
    # cuda_set_symbol(data_dim, dims)

    # 3. Memory Allocation
    extent = cuda_make_extent(dims.x, dims.y, dims.z)
    dev_array = cuda_malloc_3d_array(channel_desc, extent)

    # 4. Copy Parameters Setup
    element_size = 1 if data_type == 'uchar' else 2
    pitch = dims.x * element_size
    src_ptr = cuda_make_pitched_ptr(host_data, pitch, dims.x, dims.y)
    
    copy_params = cuda_make_3d_copy_params()
    copy_params.srcPtr = src_ptr
    copy_params.dstArray = dev_array
    copy_params.extent = extent
    copy_params.kind = cudaMemcpyHostToDevice

    # 5. Execute Copy
    cuda_copy_3d(copy_params)

    # 6. Texture Parameters
    texture_ref = cuda_create_texture_reference()
    texture_ref.normalized = True  # [S1, unofficial] uses True, [S2, unofficial] uses False [S1, unofficial][S2, unofficial]
    texture_ref.filterMode = cudaFilterModeLinear
    texture_ref.addressMode[0] = cudaAddressModeClamp
    texture_ref.addressMode[1] = cudaAddressModeClamp
    texture_ref.addressMode[2] = cudaAddressModeClamp

    # 7. Bind Texture
    cuda_bind_texture_to_array(texture_ref, dev_array, channel_desc)

    # 8. Transfer Function Loading
    dev_transfer = cuda_malloc(1024 * 4)
    cuda_memcpy(dev_transfer, transfer_func_data, 1024 * 4, cudaMemcpyHostToDevice)

    return dev_array, texture_ref, dev_transfer
```

**Edge Cases and Pitfalls:**
- **Pitch Calculation:** The source pitch must be correctly calculated as `pitch = width * sizeof(element_type)` to ensure proper memory layout during `cudaMemcpy3D` [S2, unofficial].
- **Normalized Coordinates:** Disagreement exists on whether to use normalized coordinates (`true` in [S1, unofficial], `false` in [S2, unofficial]). This affects how texture coordinates are interpreted in shaders [S1, unofficial][S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Performance:** Depends on PCIe bandwidth and GPU memory bandwidth. Not given in the sources [S1, unofficial][S2, unofficial].
- **Strengths:** Efficiently prepares data for GPU-based volume rendering [S1, unofficial][S2, unofficial].
- **Limitations:** Requires explicit memory management and binding [S1, unofficial][S2, unofficial].
- **When to use:** During the initialization phase of a CUDA-based volume rendering application [S1, unofficial][S2, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
This method is based on CUDA API calls for 3D texture management [S1, unofficial][S2, unofficial]. [S1, unofficial] originates from the unofficial GitHub repository `jacobstern/volume-viz` [S1, unofficial]. [S2, unofficial] originates from the unofficial GitHub repository `ojaisnielsen/dtu-2010-cuda-volume-rendering` [S2, unofficial].

## Sources
[S1] jacobstern/volume-viz, https://github.com/jacobstern/volume-viz, fetched 2026-10-27 (unofficial)
[S2] ojaisnielsen/dtu-2010-cuda-volume-rendering, https://github.com/ojaisnielsen/dtu-2010-cuda-volume-rendering, fetched 2026-10-27 (unofficial)
