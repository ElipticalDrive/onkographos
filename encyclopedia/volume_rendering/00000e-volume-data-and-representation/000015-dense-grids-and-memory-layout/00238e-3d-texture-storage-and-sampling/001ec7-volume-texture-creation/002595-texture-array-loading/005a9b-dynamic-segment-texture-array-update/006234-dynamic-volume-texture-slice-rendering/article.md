# Dynamic Volume Texture Slice Rendering
Also called: Depth slice rendering, Rendering to Volume Texture Slices
## Overview
Dynamic Volume Texture Slice Rendering is a technique for updating specific depth slices of a 3D volume texture by rendering into them individually using slice-specific render targets [S1, unofficial]. It solves the problem of dynamically updating volumetric data (such as fog or smoke) on the GPU by allowing fragment shaders to write directly into a chosen slice of a volume texture [S1, unofficial]. It differs from standard volume rendering by treating the volume texture as a collection of 2D slices that can be updated independently, rather than as a monolithic 3D buffer [S1, unofficial].
## How it works
### Inputs and Outputs
- **Input**: A 3D volume texture (created with `volume: true`) and a set of slice indices to update [S1, unofficial].
- **Output**: Updated color data in the specified depth slices of the volume texture [S1, unofficial].

### Data Structures
The method relies on the `RenderTarget` object with specific constructor options:
- `colorBuffer`: The 3D volume texture to render into [S1, unofficial].
- `slice`: A number specifying the depth slice index (0-based). Defaults to 0 [S1, unofficial].
- `depth`: A boolean indicating whether to use a depth buffer [S1, unofficial].
- `mipLevel`: A number or `undefined`. Set to `undefined` for the last slice to trigger mipmap regeneration for the entire volume [S1, unofficial].

### Steps
1. **Create Render Targets**: For each depth slice that needs updating, create a `RenderTarget` instance [S1, unofficial]. All render targets must share the same `colorBuffer` (the volume texture) but specify a unique `slice` index [S1, unofficial].
2. **Configure Depth Buffer**: If depth testing is required, create a separate 2D texture to act as the depth buffer, as a volume texture cannot serve as a depth buffer [S1, unofficial]. This 2D depth buffer can be shared across all slice render targets [S1, unofficial].
3. **Render to Slices**: For each slice, bind the corresponding `RenderTarget` and execute the rendering pass [S1, unofficial]. The fragment shader writes to the current depth slice [S1, unofficial].
4. **Handle Mipmaps**: If the volume texture has mipmaps enabled, they are regenerated for the entire volume after rendering to a slice because each mip level is filtered from multiple depth slices [S1, unofficial]. Set the `mipLevel` option to `undefined` for the last slice to trigger this regeneration [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Define standard graphics pipeline helpers
def create_texture(width, height, depth, volume, mipmaps):
    # Allocates a 3D texture resource with specified dimensions and flags
    return {"width": width, "height": height, "depth": depth, "volume": volume, "mipmaps": mipmaps}

def create_depth_buffer(width, height):
    # Allocates a separate 2D texture for depth testing
    return {"width": width, "height": height, "format": "DEPTH"}

def create_render_target(colorBuffer, slice, depthBuffer, depth, mipLevel):
    # Configures a render target bound to a specific volume slice
    return {"colorBuffer": colorBuffer, "slice": slice, "depthBuffer": depthBuffer, "depth": depth, "mipLevel": mipLevel}

def set_active_render_target(rt):
    # Binds the render target to the graphics pipeline
    pass

def run_shader_pass():
    # Executes the fragment shader, writing to rt.slice
    pass

# Create a 3D volume texture with mipmaps enabled
volume_texture = create_texture(width=128, height=128, depth=32, volume=True, mipmaps=True)

# Create a shared 2D depth buffer
depth_buffer = create_depth_buffer(width=128, height=128)

render_targets = []
num_slices = 32

for slice_index in range(num_slices):
    is_last_slice = (slice_index == num_slices - 1)
    rt = create_render_target(
        colorBuffer=volume_texture,
        slice=slice_index,
        depthBuffer=depth_buffer,
        depth=True,
        mipLevel=0 if not is_last_slice else None  # None triggers regeneration
    )
    render_targets.append(rt)

# Render to each slice
for rt in render_targets:
    set_active_render_target(rt)
    run_shader_pass()
```

### Parameters
- `RenderTarget.options.slice`: The depth slice index of the volume texture to render to. Defaults to 0 [S1, unofficial].
- `RenderTarget.options.mipLevel`: Set to `undefined` (or `None` in Python-like pseudocode) for the last slice to trigger mipmap regeneration [S1, unofficial].

### Edge Cases and Pitfalls
- **Multisampling**: Multisampling is not supported for volume textures because multisampled rendering cannot be resolved into a single depth slice on WebGPU [S1, unofficial]. The `samples` option is ignored with a warning [S1, unofficial].
- **Depth Buffer**: A volume texture cannot serve as a depth buffer [S1, unofficial]. A separate 2D texture must be used for depth testing [S1, unofficial].
- **Mipmap Regeneration**: Mipmaps are regenerated for the entire volume after rendering to a slice, not per-slice [S1, unofficial]. This is because each mip level is filtered from multiple depth slices [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Allows dynamic updates to volumetric data on the GPU for both WebGL2 and WebGPU backends [S1, unofficial].
- **Limitations**: Multisampling is not supported [S1, unofficial]. Mipmap regeneration affects the entire volume, which may be costly for large textures [S1, unofficial].
- **When to use**: When dynamic volumetric effects (e.g., fog, smoke) need to be updated on the GPU [S1, unofficial].
- **When not to use**: When multisampling is required for the volume texture [S1, unofficial].

## Background
This method was introduced in the PlayCanvas engine via pull request #9697, which added support for rendering to depth slices of volume textures on both WebGL2 and WebGPU [S1, unofficial]. It also added mipmap generation for volume textures on WebGPU, which was previously unsupported [S1, unofficial]. The feature was developed to enable dynamic volumetric effects, such as fog, to be rendered on the GPU [S1, unofficial].

## Sources
[S1] Render to the depth slices of volume textures, https://github.com/playcanvas/engine/pull/9697, fetched 2026-10-27 (unofficial)
