# Novel View Synthesis via Ray Interpolation & Batching
## Overview
This method generates a novel view image by interpolating between two camera poses, generating corresponding rays, batching them for GPU rendering, and assembling the output into an 8-bit RGB image [S1, unofficial]. It differs from standard single-pose rendering by explicitly handling the interpolation of ray origins and directions and managing batched execution for large images [G]. It builds on [Batched Ray Sampling and Neural Rendering](21121-batched-ray-sampling-and-neural-rendering.md) [G].
## How it works
**Inputs:**
- Two camera indices ($idx_0, idx_1$) defining the start and end poses [S1, unofficial].
- Interpolation ratio ($ratio$) between 0 and 1 [S1, unofficial].
- Resolution level ($resolution\_level$) determining the output image dimensions ($H, W$) [S1, unofficial].
- Batch size ($batch\_size$) for splitting rays [S1, unofficial].
- Boolean flag ($use\_white\_bkgd$) for background color [S1, unofficial].
- Pre-trained renderer and dataset objects [S1, unofficial].

**Outputs:**
- An 8-bit RGB image of shape $[H, W, 3]$ [S1, unofficial].

**Data Structures:**
- Rays are represented as two arrays of floats: origins ($rays\_o$) and directions ($rays\_d$), each initially of shape $[H, W, 3]$, flattened to $[N, 3]$ where $N = H \times W$, then split into batches [S1, unofficial].
- Batches are slices of these arrays of size $batch\_size$ [S1, unofficial].
- Near/far bounds are scalars per ray [S1, unofficial].

**Steps:**
1. **Interpolate Rays:** Generate rays for the intermediate camera pose by interpolating between the rays of $idx_0$ and $idx_1$ using the specified ratio and resolution level [S1, unofficial].
   $$ rays\_o, rays\_d = \text{dataset.gen\_rays\_between}(idx_0, idx_1, ratio, resolution\_level) $$
2. **Reshape and Batch:** Flatten the ray arrays to $[N, 3]$ and split them into chunks of size $batch\_size$ [S1, unofficial].
   $$ rays\_o = rays\_o.reshape(-1, 3).split(batch\_size) $$
   $$ rays\_d = rays\_d.reshape(-1, 3).split(batch\_size) $$
3. **Compute Bounds:** For each batch, calculate the near and far clipping distances based on the intersection of rays with a sphere enclosing the scene [S1, unofficial].
   $$ near, far = \text{dataset.near\_far\_from\_sphere}(rays\_o_{batch}, rays\_d_{batch}) $$
4. **Set Background:** Define the background color tensor. If $use\_white\_bkgd$ is true, use a tensor of ones; otherwise, use None [S1, unofficial].
   $$ background\_rgb = \begin{cases} [1, 1, 1] & \text{if } use\_white\_bkgd \\ \text{None} & \text{otherwise} \end{cases} $$
5. **Render Batch:** Pass the batched rays and bounds to the neural renderer. The renderer computes the fine color output [S1, unofficial].
   $$ render\_out = \text{renderer.render}(rays\_o_{batch}, rays\_d_{batch}, near, far, \text{cos\_anneal\_ratio}, background\_rgb) $$
6. **Collect Output:** Extract the fine color from the output, detach it from the computation graph, move it to CPU, and convert to NumPy. Append to a list [S1, unofficial].
   $$ out\_rgb\_fine.append(\text{render\_out}['color\_fine'].detach().cpu().numpy()) $$
7. **Assemble Image:** Concatenate all batch outputs, reshape to $[H, W, 3]$, scale by 256, clip to $[0, 255]$, and cast to uint8 [S1, unofficial].
   $$ img\_fine = (\text{np.concatenate}(out\_rgb\_fine, axis=0).reshape([H, W, 3]) \times 256).\text{safe\_clip}(0, 255).astype(\text{np.uint8}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_novel_image(dataset, renderer, idx_0, idx_1, ratio, resolution_level, batch_size, use_white_bkgd):
    # 1. Interpolate rays
    rays_o, rays_d = dataset.gen_rays_between(idx_0, idx_1, ratio, resolution_level=resolution_level)
    
    # Determine H and W from the shape of rays_o or rays_d
    H, W, _ = rays_o.shape
    
    # 2. Reshape and split into batches
    rays_o_flat = rays_o.reshape(-1, 3)
    rays_d_flat = rays_d.reshape(-1, 3)
    
    # Split into batches (standard Python list comprehension)
    o_batches = [rays_o_flat[i:i+batch_size] for i in range(0, len(rays_o_flat), batch_size)]
    d_batches = [rays_d_flat[i:i+batch_size] for i in range(0, len(rays_d_flat), batch_size)]
    
    out_rgb_fine = []
    
    # 3. Process each batch
    for rays_o_batch, rays_d_batch in zip(o_batches, d_batches):
        # 4. Compute near/far bounds
        near, far = dataset.near_far_from_sphere(rays_o_batch, rays_d_batch)
        
        # 5. Set background
        if use_white_bkgd:
            background_rgb = np.ones([1, 3])
        else:
            background_rgb = None
            
        # 6. Render
        # The sources do not specify how cos_anneal_ratio is computed [G]
        cos_anneal_ratio = 1.0 
        
        render_out = renderer.render(
            rays_o_batch, 
            rays_d_batch, 
            near, 
            far, 
            cos_anneal_ratio=cos_anneal_ratio, 
            background_rgb=background_rgb
        )
        
        # 7. Extract and store (framework tensor ops abstracted to numpy for standard Python validity)
        color_fine = np.asarray(render_out['color_fine'])
        out_rgb_fine.append(color_fine)
        
    # 8. Assemble final image
    # Concatenate along the first axis (batch axis)
    combined = np.concatenate(out_rgb_fine, axis=0)
    
    # Reshape to image dimensions
    img_fine = combined.reshape([H, W, 3])
    
    # Scale, clip, and cast
    img_fine = np.clip(img_fine * 256, 0, 255).astype(np.uint8)
    
    return img_fine
```

**Parameters:**
- $batch\_size$: Not given in the sources.
- $ratio$: Not given in the sources, but implied to be between 0 and 1.
- $resolution\_level$: Not given in the sources.

**Edge Cases:**
- If $batch\_size$ does not divide $H \times W$ evenly, the last batch will be smaller [S1, unofficial].
- Precision issues may arise during the scaling by 256 and clipping if values exceed expected ranges significantly [G].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels $H \times W$ and the number of batches [G].
- **Memory Complexity:** Linear with respect to $batch\_size$ for GPU memory, as only one batch is processed at a time [G].
- **Strengths:** Allows rendering of high-resolution images by batching, preventing out-of-memory errors. Interpolation allows for smooth novel view synthesis [G].
- **Limitations:** Requires pre-computed or easily interpolatable camera poses. The interpolation assumes linear interpolation of rays, which may not be geometrically accurate for all camera models [G].
- **When to use:** When generating intermediate views between two known poses [G].
- **When not to use:** When high geometric accuracy of the camera path is required without considering the underlying camera model's projection properties [G].

## Background
This method is part of the NeRF-Editing framework, which focuses on editing and rendering neural radiance fields [S1, unofficial]. It utilizes Jittor as the deep learning framework [S1, unofficial]. The specific implementation is found in the `exp_runner.py` script of the repository [S1, unofficial].

## Sources
[S1] IGLICT/NeRF-Editing, https://github.com/IGLICT/NeRF-Editing, fetched 2026-12-26 (unofficial)
