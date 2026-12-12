# Chunked Trilinear Volume Rendering
## Overview
Chunked Trilinear Volume Rendering is a batched ray rendering technique that processes rays in fixed-size chunks to manage memory usage during neural field evaluation [S1, unofficial]. It solves out-of-memory errors when rendering high-resolution views by iterating over subsets of rays, forwarding them through a neural field, and concatenating the results [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** `rays` tensor of shape $(N_{rays}, \dots)$, `chunk` size (integer), `device` (hardware target), and neural field function `tensorf` [S1, unofficial].
*   **Parameters:** `N_samples` (default -1, number of samples per ray), `white_bg` (default True, background color assumption), `ndc_ray` (default False, NDC coordinate transformation), `is_train` (default False, gradient tracking) [S1, unofficial].
*   **Output:** Concatenated `rgbs` tensor, `None` for `alphas`, concatenated `depth_maps` tensor, `None` for `weights`, `None` for `uncertainties` [S1, unofficial].

**Data Structures:**
*   `rgbs`: List of tensors, each of shape $(chunk, \dots)$, accumulated during the loop [S1, unofficial].
*   `depth_maps`: List of tensors, each of shape $(chunk, \dots)$, accumulated during the loop [S1, unofficial].
*   `rays_chunk`: Tensor of shape $(chunk, \dots)$, a slice of the input rays moved to the target device [S1, unofficial].

**Steps:**
1.  Initialize empty lists `rgbs` and `depth_maps` [S1, unofficial].
2.  Calculate total number of rays: $N_{rays\_all} = \text{rays.shape}[0]$ [S1, unofficial].
3.  Calculate the number of chunks: $N_{chunks} = \lfloor N_{rays\_all} / \text{chunk} \rfloor + (1 \text{ if } N_{rays\_all} \% \text{chunk} > 0 \text{ else } 0)$ [S1, unofficial].
4.  Iterate `chunk_idx` from $0$ to $N_{chunks} - 1$:
    a.  Extract the chunk of rays: `rays_chunk` = `rays`[$\text{chunk\_idx} \times \text{chunk} : (\text{chunk\_idx} + 1) \times \text{chunk}$] [S1, unofficial].
    b.  Move `rays_chunk` to the specified `device` [S1, unofficial].
    c.  Perform forward pass through the neural field: `rgb_map`, `depth_map` = `tensorf`(`rays_chunk`, `is_train`=`is_train`, `white_bg`=`white_bg`, `ndc_ray`=`ndc_ray`, `N_samples`=`N_samples`) [S1, unofficial].
    d.  Append `rgb_map` to `rgbs` and `depth_map` to `depth_maps` [S1, unofficial].
5.  Concatenate all `rgbs` along the ray dimension and return the result, along with `None` for the other outputs [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate(tensors, dim=0):
    """Concatenate a list of tensors along the specified dimension."""
    if not tensors:
        return None
    # Determine output shape by summing sizes along dim
    out_shape = list(tensors[0].shape)
    out_shape[dim] = sum(t.shape[dim] for t in tensors)
    # Allocate output buffer and copy slices
    output = empty(out_shape, dtype=tensors[0].dtype)
    offset = 0
    for t in tensors:
        slice_obj = [slice(None)] * len(out_shape)
        slice_obj[dim] = slice(offset, offset + t.shape[dim])
        output[tuple(slice_obj)] = t
        offset += t.shape[dim]
    return output

def chunked_trilinear_volume_rendering(rays, chunk, device, tensorf, is_train=False, white_bg=True, ndc_ray=False, N_samples=-1):
    """
    Renders volume using chunked ray processing to manage memory.
    
    Args:
        rays: Tensor of ray origins and directions.
        chunk: Integer size of each processing chunk.
        device: Target hardware device (e.g., 'cuda').
        tensorf: Neural field function accepting rays_chunk and parameters.
        is_train: Boolean, enables gradient tracking.
        white_bg: Boolean, assumes white background for compositing.
        ndc_ray: Boolean, enables NDC coordinate transformation.
        N_samples: Integer, number of samples per ray (-1 for default).
        
    Returns:
        rgbs: Concatenated RGB images.
        alphas: None.
        depth_maps: Concatenated depth maps.
        weights: None.
        uncertainties: None.
    """
    rgbs = []
    depth_maps = []
    
    # Calculate total rays
    N_rays_all = rays.shape[0]
    
    # Calculate number of chunks
    num_chunks = N_rays_all // chunk + int(N_rays_all % chunk > 0)
    
    for chunk_idx in range(num_chunks):
        # Extract chunk bounds
        start_idx = chunk_idx * chunk
        end_idx = (chunk_idx + 1) * chunk
        
        # Slice rays and move to device
        rays_chunk = rays[start_idx:end_idx].to(device)
        
        # Forward pass through neural field
        rgb_map, depth_map = tensorf(
            rays_chunk, 
            is_train=is_train, 
            white_bg=white_bg, 
            ndc_ray=ndc_ray, 
            N_samples=N_samples
        )
        
        # Append results
        rgbs.append(rgb_map)
        depth_maps.append(depth_map)
        
    # Concatenate results
    final_rgbs = concatenate(rgbs, dim=0)
    final_depth_maps = concatenate(depth_maps, dim=0)
    
    # Explicitly return None for unused outputs to prevent pipeline crashes
    return final_rgbs, None, final_depth_maps, None, None
```

**Edge Cases and Pitfalls:**
*   **Return Value Unpacking:** The method explicitly returns `None` for `alphas`, `weights`, and `uncertainties` [S1, unofficial]. Pipelines expecting full volumetric outputs (five return values) will crash or produce invalid data if they attempt to unpack these values [S1, unofficial].
*   **Partial Chunks:** The last chunk may contain fewer rays than `chunk` if $N_{rays\_all}$ is not divisible by `chunk` [S1, unofficial]. The slicing logic handles this correctly via Python's list slicing behavior [S1, unofficial].

## Subtopics

### Hybrid Texture-Mapping Volume Rendering
A hybrid rendering approach combining forward and backward projection concepts, implemented using texture-mapping hardware to optimize the blending operation [S2]. It operates by iterating over voxels $(x_m, y_m, z_m)$ starting at the image plane and going distance $L$ [S2]. For each voxel, it intersects a slicing plane at $l_m$ parallel to the view plane $V_c$ and trilinearly interpolates the volume function $f$ [S2]. The texture-mapped slice is then blended (weighted sum) into the framebuffer $V_c$ [S2]. Finally, $V_c$ is attenuated by $\frac{d}{s^2+t^2+d^2}$ to handle pathlength differences for off-center pixels [S2]. This method leverages fast texture-mapping hardware for the blending operation [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources.

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Prevents out-of-memory errors in high-resolution rendering [S1, unofficial].
*   **Limitations:** Does not provide intermediate volumetric data (alphas, weights, uncertainties) [S1, unofficial].

**When to Use:**
*   Use when rendering large volumes with neural fields where memory is a constraint [S1, unofficial].
*   Use when only RGB and depth outputs are required [S1, unofficial].

**When Not to Use:**
*   Do not use when intermediate volumetric data (alphas, weights, uncertainties) is needed for downstream processing [S1, unofficial].

## Background
The method originates from the implementation of Collaborative Neural Radiance Fields for Novel View Synthesis [S1, unofficial]. It is an unofficial implementation found in a GitHub repository [S1, unofficial].

## Sources
[S1] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S2] Tomographic image reconstruction and rendering with texture-mapping hardware, https://doi.org/10.1117/12.179259, fetched 2026-10-26
