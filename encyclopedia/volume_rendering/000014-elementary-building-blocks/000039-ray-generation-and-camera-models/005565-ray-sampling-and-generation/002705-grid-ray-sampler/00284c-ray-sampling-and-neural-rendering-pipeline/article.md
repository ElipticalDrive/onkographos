# Ray Sampling and Neural Rendering Pipeline

Also called: Ray Bundle Generation

## Overview
This method generates camera rays from pixel coordinates and camera parameters, passes them through an implicit neural renderer, and extracts rendered features (such as RGB color or geometry) into image tensors [S1, unofficial]. It differs from its siblings, which focus on specific sampling strategies (e.g., stratified, near-middle-far, or PDF-based), by encompassing the entire pipeline from ray generation to final image tensor extraction and optional saving [S1, unofficial].

## How it works
**Inputs:**
- Camera parameters (intrinsic and extrinsic matrices, or a `CamerasBase` object) [S1, unofficial].
- Image size (`cfg.data.image_size`): target resolution `[width, height]` [S1, unofficial].
- Light location (optional, for lighting calculations) [S1, unofficial].
- Feature key (`feat`): specifies the output channel to render ('color' or 'geometry') [S1, unofficial].
- Pre-trained implicit model [S1, unofficial].

**Outputs:**
- Rendered image tensor of shape `[height, width, 3]` for the specified feature [S1, unofficial].

**Data Structures:**
- `RayBundle`: Contains `origins` (shape `[num_rays, 3]`) and `directions` (shape `[num_rays, 3]`) [S1, unofficial].
- `xy_grid`: 2D grid of pixel coordinates [S1, unofficial].
- `out`: Dictionary-like output from the model, containing feature tensors of shape `[batch_size, num_rays, 3]` [S1, unofficial].

**Steps:**
1. **Initialize Model:** Load the pre-trained model and set it to evaluation mode. Move the model to the GPU if available [S1, unofficial].
2. **Compute Light Direction (Optional):** If lighting is required, compute the light direction vector from the light location to the scene origin. Normalize this vector [S1, unofficial].
3. **Generate Pixel Grid:** Create a grid of pixel coordinates corresponding to the target image size and camera parameters [S1, unofficial].
4. **Generate Ray Bundle:** Convert pixel coordinates into 3D camera rays (origins and directions) [S1, unofficial].
5. **Execute Forward Pass:** Pass the `ray_bundle` and optional `light_dir` through the model [S1, unofficial].
6. **Extract and Reshape Output:** Select the desired feature from the output dictionary. Reshape the tensor from `[batch_size, num_rays, 3]` to `[height, width, 3]` and convert to a NumPy array [S1, unofficial].
7. **Save Image (Optional):** If requested, save the rendered image to disk [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

class RayBundle:
    def __init__(self, origins, directions):
        self.origins = origins
        self.directions = directions

class Model(torch.nn.Module):
    # Model class definition not provided in sources [G]
    def __init__(self, cfg): super().__init__()
    def forward(self, ray_bundle, light_dir):
        return {'color': torch.zeros(1, ray_bundle.origins.shape[0], 3), 
                'geometry': torch.zeros(1, ray_bundle.origins.shape[0], 3)}

def get_pixels_from_image(image_size, camera):
    width, height = image_size
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width))
    return torch.stack([x, y], dim=-1).float()

def get_rays_from_pixels(xy_grid, image_size, camera):
    width, height = image_size
    uv = xy_grid / torch.tensor([width - 1, height - 1], device=xy_grid.device).float() * 2.0 - 1.0
    directions = torch.nn.functional.normalize(torch.cat([uv, torch.ones(height * width, 1, device=uv.device)], dim=-1), dim=-1)
    origins = torch.zeros(height * width, 3, device=uv.device)
    return RayBundle(origins=origins, directions=directions)

def run_pipeline(cfg, camera, light_location, feat, file_prefix, cam_idx):
    model = Model(cfg)
    model = model.cuda()
    model.eval()

    origin = torch.tensor([0.0, 0.0, 0.0], device="cuda")
    light_dir = light_location - origin
    light_dir = torch.nn.functional.normalize(light_dir, dim=-1).view(-1, 3)

    xy_grid = get_pixels_from_image(cfg.data.image_size, camera)
    ray_bundle = get_rays_from_pixels(xy_grid, cfg.data.image_size, camera)

    out = model(ray_bundle, light_dir)

    image = np.array(out[feat].view(cfg.data.image_size[1], cfg.data.image_size[0], 3).detach().cpu())
    plt.imsave(f"{file_prefix}_{cam_idx}.png", image)
    return image
```

**Parameters:**
- `cfg.data.image_size`: `[width, height]` [S1, unofficial].
- `feat`: 'color' or 'geometry' [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Light Direction Assumption:** The light direction computation assumes the object is at the origin. If the object is offset, the lighting will be incorrect [S1, unofficial]. A TODO flag in the source code highlights this issue [S1, unofficial].
- **Model Mode:** Ensure the model is in `eval()` mode to disable dropout and other training-specific behaviors [S1, unofficial].
- **Device Placement:** Ensure all tensors (ray bundle, light direction) are on the same device as the model (e.g., CUDA) [S1, unofficial].

## Subtopics

### [Batched Ray Sampling and Neural Rendering](21121-batched-ray-sampling-and-neural-rendering.md)
A procedure to render RGB, Depth, and Accumulation maps for a set of latent codes and camera poses using a pre-trained NeRF generator. It handles batching and post-processing of outputs, reshaping them into image tensors. It differs from standard ray marching by operating on a batch of latent vectors and camera poses simultaneously, optimizing throughput for inference.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Performance depends heavily on the neural network architecture and hardware (GPU) [S1, unofficial].
- **Strengths:** High-level abstraction, easy to use for inference, supports multiple features (color, geometry) [S1, unofficial].
- **Limitations:** Assumes object at origin for lighting [S1, unofficial]. Requires pre-trained model.

## Background
Not given in the sources.

## Sources
[S1] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
