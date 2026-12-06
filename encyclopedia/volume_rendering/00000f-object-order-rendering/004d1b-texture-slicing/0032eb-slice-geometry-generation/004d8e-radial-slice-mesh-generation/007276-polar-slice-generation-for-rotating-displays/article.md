# Polar Slice Generation for Rotating Displays

Also called: 24-Slice Orthographic Rendering, Blender Polar Slice Generation for Rotating Volumetric Displays, Polar Coordinate Voxel Export

## Overview
Generates discrete volumetric data in 3D polar coordinates $(r, \theta, z)$ for a rotating volumetric display by rendering orthographic camera views of a boolean-intersected slice through a 3D object at 24 evenly spaced rotation angles [S1, unofficial]. It differs from multi-view stereoscopy by using a single camera and a dynamic boolean modifier to extract slices, avoiding the complexity of managing multiple cameras and their associated modifiers [S1, unofficial].

## How it works
**Inputs:**
- 3D geometry (e.g., wireframe cube) [S1, unofficial].
- Target resolution: 8x10 pixels [S1, unofficial].
- Number of slices: 24 [S1, unofficial].
- Display bit-depth: 1 (binary on/off) [S1, unofficial].

**Outputs:**
- 24 binary PNG images representing slices [S1, unofficial].
- A header file containing the parsed voxel data for embedded code [S1, unofficial].

**Data Structures:**
- Each slice is an 8x10 grid of bits [S1, unofficial].
- The final volume is a sequence of these grids indexed by $\theta$ [S1, unofficial].

**Steps:**
1. Create target 3D geometry (e.g., a wireframe cube) [S1, unofficial].
2. Rotate the geometry to the desired orientation:
   - Rotate X by $45^\circ$ ($\pi/4$ radians) [S1, unofficial].
   - Rotate Y by $\phi = \arctan(1/\sqrt{2})$ radians [S1, unofficial].
3. Create a thin slice object (a cube reshaped to be slice-like) [S1, unofficial].
4. Apply a boolean modifier between the geometry and the slice object to intersect them [S1, unofficial].
5. Parent both the camera and the slice object to an empty object [S1, unofficial].
6. Configure the camera:
   - Set projection to orthographic [S1, unofficial].
   - Set resolution to 8x10 pixels [S1, unofficial].
   - Set background to black [S1, unofficial].
7. Configure the geometry material to be emissive [S1, unofficial].
8. In the compositor, add a color ramp to threshold the output to 1-bit (binary) [S1, unofficial].
9. Animate the empty's Z rotation to cycle through 24 angles [S1, unofficial]. The rotation angle for frame `frame` is calculated as:
   $$ \theta_{\text{frame}} = \frac{\text{frame}}{24} \times 2\pi $$
10. Render the animation to produce 24 PNG slices [S1, unofficial].
11. Parse the PNGs into a header file for embedded code [S1, unofficial].

**Formulas:**
- Camera rotation angle: $\theta_{\text{frame}} = (\text{frame}/24) \times 2\pi$ for $\text{frame} \in [0, 23]$ [S1, unofficial].
- Cube Y-rotation: $\phi_{\text{frame}} = \lfloor \text{frame}/24 \rfloor \times \pi/24$ [S1, unofficial].

**Parameters:**
- Camera resolution: 8x10 pixels [S1, unofficial].
- Number of slices: 24 [S1, unofficial].
- Slice thickness: Thin cube (exact thickness not specified, visually adjusted) [S1, unofficial].
- Bit-depth: 1 [S1, unofficial].

**Pitfalls:**
- Continuous rotation during data generation is viable, but discrete frames are preferred to allow playback speed adjustment based on motor RPM [S1, unofficial].
- Slow simulation time scales can cause instabilities in fluid solvers if fluid data is used [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import os
from PIL import Image

def generate_polar_slices(geometry_mesh, slice_mesh, output_dir, num_slices=24):
    # Step 1-2: Setup geometry and apply fixed orientation
    geometry_mesh.rotation_euler = (math.pi / 4, math.atan(1 / math.sqrt(2)), 0)
    
    # Step 3-4: Setup slice and boolean intersection
    slice_mesh.scale = (1.0, 1.0, 0.1)  # Visually adjusted thin slice
    bool_modifier = geometry_mesh.modifiers.new(name="Boolean", type='BOOLEAN')
    bool_modifier.object = slice_mesh
    bool_modifier.operation = 'INTERSECT'
    
    # Step 5: Parent to empty transform container
    empty = create_empty()
    geometry_mesh.parent = empty
    slice_mesh.parent = empty
    
    # Step 6-7: Setup orthographic camera and emissive material
    camera = setup_orthographic_camera(resolution=(8, 10), background_color=(0, 0, 0))
    camera.parent = empty
    geometry_mesh.material = create_emissive_material()
    
    # Step 8: Setup compositor threshold
    compositor = setup_compositor_threshold(bit_depth=1)
    
    # Step 9-10: Render frames
    os.makedirs(output_dir, exist_ok=True)
    for frame in range(num_slices):
        # Apply rotation driver formula
        empty.rotation_euler = (0, 0, (frame / num_slices) * 2 * math.pi)
        
        # Render frame
        frame_image = render_scene(camera, compositor)
        frame_path = os.path.join(output_dir, f"slice_{frame:02d}.png")
        frame_image.save(frame_path)
        
    # Step 11: Parse PNGs to header
    parse_slices_to_header(output_dir, num_slices)

def create_empty():
    return {"type": "empty", "rotation": (0, 0, 0)}

def setup_orthographic_camera(resolution, background_color):
    return {"type": "orthographic", "resolution": resolution, "background": background_color}

def create_emissive_material():
    return {"type": "emissive", "strength": 1.0, "color": (1.0, 1.0, 1.0)}

def setup_compositor_threshold(bit_depth):
    return {"node": "color_ramp", "threshold": 0.5, "output_bits": bit_depth}

def render_scene(camera, compositor):
    # Simulates rendering the boolean-intersected slice with thresholding
    return Image.new("L", camera["resolution"], 0)

def parse_slices_to_header(output_dir, num_slices):
    header_data = []
    for i in range(num_slices):
        img = Image.open(os.path.join(output_dir, f"slice_{i:02d}.png"))
        header_data.append(img.tobytes())
    write_c_header(header_data)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simple setup using standard boolean operations; discrete frames allow for precise control over playback speed relative to motor RPM [S1, unofficial].
- **Limitations:** Limited to binary (on/off) voxels; resolution is fixed at 8x10 pixels; requires post-processing to convert images to embedded code format [S1, unofficial].
- **When to use:** For generating volumetric data for custom rotating volumetric LED displays with low resolution and binary output [S1, unofficial].
- **When not to use:** When higher resolution or multi-bit depth is needed [S1, unofficial].

## Background
Originated from a project to create a custom RP2040-based rotating volumetric LED display prototype [S1, unofficial]. The method was developed to generate volumetric data in 3D polar coordinates $(r, \theta, z)$ for display on this hardware [S1, unofficial]. It was chosen over multi-view stereoscopy because multi-view does not easily support dynamic boolean modifiers per camera, and manually adding 24 cameras is cumbersome [S1, unofficial].

## Sources
[S1] Tiny volumetric display, https://mitxela.com/projects/candle, fetched 2026-10-26 (unofficial)
