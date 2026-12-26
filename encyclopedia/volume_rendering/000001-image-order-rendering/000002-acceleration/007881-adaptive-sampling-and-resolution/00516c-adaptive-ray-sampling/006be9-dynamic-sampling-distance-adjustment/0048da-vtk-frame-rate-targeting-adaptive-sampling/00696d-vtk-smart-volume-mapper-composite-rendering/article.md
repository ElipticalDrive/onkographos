# VTK Smart Volume Mapper Composite Rendering

Also called: vtkSmartVolumeMapper

## Overview
The VTK Smart Volume Mapper configures a volume rendering pipeline using a smart mapper with composite blending and interactive sample distance adjustment for real-time MRI visualization [S1, unofficial]. It builds on [VTK Frame Rate Targeting & Adaptive Sampling](12375-vtk-frame-rate-targeting-adaptive-sampling.md) to adjust sampling density during interactive sessions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume dataset (e.g., `vtkImageData` or `vtkStructuredPoints`).
- Output: Rendered image displayed via a `vtkVolume` actor in a `vtkRenderer` [S1, unofficial].

**Data Structures:**
1. `vtkVolumeProperty`: Stores transfer functions (opacity, color), lighting parameters, and interpolation settings [S1, unofficial].
2. `vtkSmartVolumeMapper`: Handles ray casting and adaptive sampling distance adjustment [S1, unofficial].
3. `vtkVolume`: Actor combining mapper and property for scene integration [S1, unofficial].
4. `vtkRenderer`: Manages the rendering context and actor list [S1, unofficial].

**Steps:**
1. Create a `vtkVolumeProperty` object and configure lighting and interpolation [S1, unofficial].
2. Instantiate the `vtkSmartVolumeMapper`, set the input volume data, and configure `InteractiveUpdateRate` and `MaxMemoryInBytes` [S1, unofficial].
3. Attach the mapper and property to a `vtkVolume` actor [S1, unofficial].
4. Add the `vtkVolume` actor to the renderer [S1, unofficial].

**Formulas:** Not given in the sources.

**Parameters:**
- `InteractiveUpdateRate`: Target frame rate (Hz) for interactive updates during camera movement or data changes [S1, unofficial].
- `MaxMemoryInBytes`: Hard limit on GPU/CPU memory allocated for the volume rendering cache [S1, unofficial].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class VolumeProperty:
    def __init__(self):
        self.lighting = True
        self.interpolation = "linear"
        self.transfer_functions = {} # Color and opacity maps [G]

class SmartVolumeMapper:
    def __init__(self):
        self.input_data = None
        self.interactive_update_rate = 30.0
        self.max_memory_bytes = 0
    def set_input_data(self, data): self.input_data = data
    def set_interactive_update_rate(self, rate): self.interactive_update_rate = rate
    def set_max_memory_in_bytes(self, b): self.max_memory_bytes = b

class Volume:
    def __init__(self):
        self.mapper = None
        self.property = None
    def set_mapper(self, m): self.mapper = m
    def set_property(self, p): self.property = p

class Renderer:
    def __init__(self): self.actors = []
    def add_actor(self, a): self.actors.append(a)

def setup_smart_volume_mapper(volume_data, interactive_update_rate, max_memory_bytes):
    # Step 1: Initialize volume property
    property = VolumeProperty()
    # Step 2: Configure mapper with adaptive parameters
    mapper = SmartVolumeMapper()
    mapper.set_input_data(volume_data)
    mapper.set_interactive_update_rate(interactive_update_rate)
    mapper.set_max_memory_in_bytes(max_memory_bytes)
    # Step 3: Create volume actor
    volume = Volume()
    volume.set_mapper(mapper)
    volume.set_property(property)
    return volume

def add_to_renderer(renderer, volume):
    # Step 4: Attach actor to rendering context
    renderer.add_actor(volume)
```

## Subtopics

### [VTK Smart Volume Mapper Mode Switching](20920-vtk-smart-volume-mapper-mode-switching.md)
A variant that explicitly toggles between high-quality and fast rendering modes by adjusting window resolution and volume mapper sample distance based on interaction state (static vs. rotation). It differs from standard adaptive sampling by enforcing discrete, mode-specific presets for resolution and sampling density rather than continuous frame-rate feedback loops alone. It is chosen when the application requires distinct visual fidelity levels for different interaction states.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Maintains interactive frame rates during camera movement or data changes [S1, unofficial].
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The method configures a VTK volume rendering pipeline using a smart mapper with composite blending and interactive sample distance adjustment for real-time MRI visualization [S1, unofficial].

## Sources
[S1] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
