# Volume Upload via Staging Buffer

Also called: GPU Memory Transfer via Staging, Staging Buffer Upload

## Overview
This method transfers dense 3D volume data from host memory to device-local GPU memory using an intermediate staging buffer [S1, unofficial]. It solves the problem of populating a 3D texture when the source data resides in host-accessible memory that cannot be directly bound to device-local image resources [S1, unofficial]. It differs from [Device Volume Snapshot](2246-device-volume-snapshot.md) by explicitly separating host-visible coherent memory from device-local storage to ensure correct memory ordering and performance [S1, unofficial].

## How it works
**Inputs:**
- `dims`: Volume dimensions `nx`, `ny`, `nz` [S1, unofficial].
- `field`: Host-side data array [S1, unofficial].
- `kChannels`: Number of channels per voxel [S1, unofficial].
- `kVolumeFormat`: Image format [S1, unofficial].

**Outputs:**
- 3D image handle [S1, unofficial].
- Image view handle [S1, unofficial].
- Device-local memory object bound to the image [S1, unofficial].

**Data Structures:**
1. **Volume Dimensions (`GridDims`)**: `nx`, `ny`, `nz` (uint32), `count()` returns `nx * ny * nz` [S1, unofficial].
2. **Staging Buffer**: Size `byteSize`, usage `eTransferSrc`, sharing mode `eExclusive` [S1, unofficial].
3. **3D Image**: Type `e3D`, format `kVolumeFormat`, extent `(nx, ny, nz)`, mipLevels 1, arrayLayers 1, samples `e1`, tiling `eOptimal`, usage `eSampled | eTransferDst | eTransferSrc`, initialLayout `eUndefined` [S1, unofficial].
4. **Image View**: Type `e3D`, format `kVolumeFormat`, subresourceRange aspect `eColor`, baseMipLevel 0, levelCount 1, baseArrayLayer 0, layerCount 1 [S1, unofficial].

**Steps:**
1. **Validate Dimensions**: Check if `dims.nx`, `dims.ny`, or `dims.nz` exceed `limits.maxImageDimension3D` [S1, unofficial]. If any dimension exceeds the limit, return `Errc::unsupported_configuration` [S1, unofficial].
2. **Calculate Size**: Compute `byteSize = dims.count() * kChannels * sizeof(float)` [S1, unofficial].
3. **Allocate Device Memory**: Allocate device-local memory for the 3D image [S1, unofficial].
4. **Allocate Staging Memory**: Allocate host-visible, host-coherent memory for the staging buffer [S1, unofficial].
5. **Populate Staging Buffer**: Map staging memory, create a `std::span<float>` of size `dims.count() * kChannels`, and call `deriveField<T>` to populate it with field data, returning `autoRange` [S1, unofficial].
6. **Unmap Staging Memory**: Unmap the staging memory after population [S1, unofficial].
7. **Create Image and View**: Create the 3D image and image view with the specified layouts and usage flags [S1, unofficial].
8. **Transfer Data**: Record transfer commands and submit the command buffer to copy data from the staging buffer to the device image [G].
9. **Cleanup**: Destroy the staging buffer and its associated memory after transfer completion [S1, unofficial].

**Formula:**
$$ \text{byteSize} = \text{dims.count()} \times \text{kChannels} \times \text{sizeof(float)} $$
[S1, unofficial]

**Pitfalls:**
- **Destruction Order**: Memory and objects must be destroyed in reverse order to avoid freeing memory bound to destroyed objects: `imageMem`, `image`, `view`, `stagingMem`, `staging` [S1, unofficial].
- **Memory Coherence**: The staging buffer memory must be `HOST_COHERENT` to avoid explicit cache flush/invalidate calls, or explicit flush/invalidate operations must be used [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations defined for self-containment
def allocate_memory(size, properties): return MemoryObject(size, properties)
def map_memory(mem): return mem.mapped_pointer
def std_span_float(ptr, count): return Span(ptr, count)
def derive_field(span, data): span[:] = data; return (min(data), max(data))
def unmap_memory(mem): mem.unmap()
def create_image(type, format, extent, mip_levels, array_layers, samples, tiling, usage, initial_layout): return ImageObject(type, format, extent, mip_levels, array_layers, samples, tiling, usage, initial_layout)
def bind_memory(image, mem): image.bind(mem)
def create_image_view(image, type, format, subresource_range): return ImageViewObject(image, type, format, subresource_range)
def record_command_buffer(): return CommandBuffer()
def transition_layout(cmd, old, new): cmd.transition(old, new)
def copy_buffer_to_image(cmd, buf, img, layout): cmd.copy(buf, img, layout)
def submit_and_wait(): pass
def destroy_buffer(buf): buf.destroy()
def free_memory(mem): mem.free()

def upload_volume(dims, field_data, k_channels, k_volume_format, device_limits):
    # 1. Validate dimensions
    if dims.nx > device_limits.max_image_dimension_3D or \
       dims.ny > device_limits.max_image_dimension_3D or \
       dims.nz > device_limits.max_image_dimension_3D:
        raise Error(Errc.unsupported_configuration, "Dimensions exceed device limits")

    # 2. Calculate size
    byte_size = dims.count() * k_channels * sizeof(float)

    # 3. Allocate device-local memory for the 3D image
    image_mem = allocate_memory(size=get_image_memory_requirements(), properties=DEVICE_LOCAL)

    # 4. Allocate host-visible, host-coherent memory for the staging buffer
    staging_mem = allocate_memory(size=byte_size, properties=HOST_VISIBLE | HOST_COHERENT)

    # 5. Map staging memory, create span, populate with deriveField
    mapped_ptr = map_memory(staging_mem)
    span = std_span_float(mapped_ptr, dims.count() * k_channels)
    auto_range = derive_field(span, field_data)
    unmap_memory(staging_mem)

    # 6. Create 3D image
    image = create_image(
        type=IMAGE_3D, format=k_volume_format,
        extent=(dims.nx, dims.ny, dims.nz),
        mip_levels=1, array_layers=1, samples=1,
        tiling=OPTIMAL, usage=SAMPLED | TRANSFER_DST | TRANSFER_SRC,
        initial_layout=UNDEFINED
    )
    bind_memory(image, image_mem)

    # 7. Create image view
    view = create_image_view(
        image=image, type=IMAGE_VIEW_3D, format=k_volume_format,
        subresource_range=ImageSubresourceRange(
            aspect=COLOR, base_mip=0, level_count=1,
            base_array=0, layer_count=1
        )
    )

    # 8. Transfer data (standard command buffer recording and submission [G])
    cmd = record_command_buffer()
    transition_layout(cmd, UNDEFINED, TRANSFER_DST_OPTIMAL)
    copy_buffer_to_image(cmd, staging_buffer, image, TRANSFER_DST_OPTIMAL)
    transition_layout(cmd, TRANSFER_DST_OPTIMAL, SHADER_READ_ONLY_OPTIMAL)
    submit_and_wait()

    # 9. Cleanup staging
    destroy_buffer(staging_buffer)
    free_memory(staging_mem)

    return image, view, image_mem
```

## Subtopics

### Volume Readback via Staging Buffer
This variant transfers data from the GPU back to the host [S1, unofficial]. It allocates a host-visible, host-coherent staging buffer with usage `eTransferDst` and sharing mode `eExclusive` [S1, unofficial]. It copies `byteSize` bytes from the device image to the staging buffer, maps the staging memory, copies the data into a `std::vector<float>`, unmaps the memory, and returns a `VolumeReadback` struct containing `dims` and `data` [S1, unofficial]. The byte size is calculated identically: `byteSize = dims.count() * kChannels * sizeof(float)` [S1, unofficial].

## Operating characteristics
- **Time Complexity**: O(N) where N is the number of voxels, dominated by the memory copy operation [G].
- **Memory Complexity**: O(N) for the staging buffer in addition to the device-local volume storage [G].
- **Strengths**: Works with standard host memory and ensures optimal device-local tiling for the final texture [S1, unofficial].
- **Limitations**: Requires extra memory for the staging buffer and involves explicit memory management and synchronization [G].
- **When to use**: When volume data is generated on the CPU and needs to be uploaded to a device-local 3D texture for rendering [S1, unofficial].
- **When not to use**: When data is already on the GPU or when unified memory is available and performance allows direct mapping [G].

## Background
This method is derived from the `imaginaryVolumes` project and follows the common pattern of using a staging buffer to bridge the gap between host-accessible memory and device-local image resources [S1, unofficial]. It ensures that the 3D texture is stored in optimal tiling for sampling while allowing efficient host-side population [S1, unofficial].

## Sources
[S1] steubengineer/imaginaryVolumes, https://github.com/steubengineer/imaginaryVolumes, fetched 2026-10-26 (unofficial)
