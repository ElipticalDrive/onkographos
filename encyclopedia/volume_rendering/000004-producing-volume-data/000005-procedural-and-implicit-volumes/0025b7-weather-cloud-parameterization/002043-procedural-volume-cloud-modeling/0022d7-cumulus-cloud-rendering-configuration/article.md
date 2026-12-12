# Cumulus Cloud Rendering Configuration


## Overview
Cumulus Cloud Rendering Configuration is a procedural technique for generating and rendering volumetric cloud layers using 2D noise-based textures projected onto geometric primitives such as planes or domes [S2, unofficial]. It solves the problem of efficiently simulating cloud cover in real-time simulations by managing layer ordering and environment integration to satisfy OpenGL transparency blending requirements [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Noise parameters (`octaves`, `cutoff`, `frequency`, `amplitude`, `persistence`, `density`), texture resolution (`texSize`), layer height, and an optional name [S2, unofficial].
- **Outputs:** Rendered cloud layers with alpha transparency, integrated into a scene graph [S2, unofficial].

**Data Structures:**
The core data structure is a `CloudPlane` (or `CloudDome`) object [S2, unofficial].
- **Texture Layout:** Uses a single-channel (alpha-only) texture, reducing memory usage to 1/4 of standard RGBA textures [S2, unofficial].
- **Resolution:** Must be a power of 2 (e.g., 256, 512, 1024) [S2, unofficial].

**Steps:**
1. **Instantiate Cloud Layer:** Create a cloud layer object by passing noise parameters and geometric properties to the constructor [S2, unofficial].
2. **Register with Environment:** Add the cloud layer to the simulation's `Environment` object, which is typically aggregated within a `Weather` instance [S2, unofficial].
3. **Add to Scene:** Add the `Environment` (containing the cloud layers) to the application as a drawable [S2, unofficial].
4. **Render Order:** Render cloud layers from furthest to closest to satisfy OpenGL transparency and blend function requirements [S2, unofficial].

**Parameters and Typical Values:**
- **Octaves:** Controls noise detail. Example: 10 [S2, unofficial].
- **Cutoff:** Controls cloud covering area. Higher values reduce coverage. Example: 0.6 to 0.8 [S2, unofficial].
- **Frequency:** Controls cloud size. Higher frequency yields smaller clouds. Example: 3 to 6 [S2, unofficial].
- **Amplitude:** Controls noise intensity. Example: 0.5 to 1.0 [S2, unofficial].
- **Persistence:** Controls octave decay. Example: 0.4 to 0.7 [S2, unofficial].
- **Density:** Controls opacity. Example: 0.95 to 0.96 [S2, unofficial].
- **texSize:** Texture resolution. Typical: 512x512; Smooth: 1024x1024; Low memory: 256x256 [S2, unofficial].
- **Height:** Distance from the ground (x-y plane). Example: 900 to 1400 units [S2, unofficial].

**Pitfalls:**
- **Tessellation Artifacts:** Loose tessellation of cloud quads results in uniform color across inner vertices, which can reduce realism but may add visual appeal in some contexts [S2, unofficial].
- **Memory Constraints:** Using RGBA textures instead of alpha-only increases memory usage by 4x. For three 1024x1024 layers, RGBA requires 12 Mb vs 3 Mb for alpha-only [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class CloudPlane:
    def __init__(self, octaves, cutoff, frequency, amplitude, persistence, density, tex_size, height, name=""):
        self.octaves = octaves
        self.cutoff = cutoff
        self.frequency = frequency
        self.amplitude = amplitude
        self.persistence = persistence
        self.density = density
        self.tex_size = tex_size
        self.height = height
        self.name = name

class Environment:
    def __init__(self):
        self.effects = []
    def add_effect(self, effect):
        self.effects.append(effect)

class Weather:
    def __init__(self):
        self.environment = Environment()
    def get_environment(self):
        return self.environment

class Application:
    def __init__(self):
        self.drawables = []
    def add_drawable(self, drawable):
        self.drawables.append(drawable)

def configure_cloud_layers():
    # 1. Instantiate Cloud Layers
    layers = [
        CloudPlane(10, 0.6, 3, 0.5, 0.7, 0.95, 1024, 1400, "Low layer"),
        CloudPlane(10, 0.7, 6, 1.0, 0.4, 0.96, 1024, 1200, "Medium layer"),
        CloudPlane(10, 0.8, 6, 1.0, 0.4, 0.96, 1024, 900, "High layer")
    ]

    # 2. Register with Environment
    weather = Weather()
    for layer in layers:
        weather.get_environment().add_effect(layer)

    # 3. Add to Scene
    application = Application()
    application.add_drawable(weather.get_environment())

    # 4. Render Order: Furthest to closest
    sorted_layers = sorted(layers, key=lambda l: l.height, reverse=True)
    for layer in sorted_layers:
        # Engine handles actual OpenGL rendering here
        pass
```

## Subtopics

### CloudPlane
A specific implementation of cloud rendering using 2D planes that uses alpha-only textures to save memory (75% less than RGBA) and requires manual layer ordering (furthest to closest) for correct transparency blending [S2, unofficial]. Choose this for real-time simulations with limited GPU memory where layered cloud cover is sufficient [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Alpha-only textures use 1/4 the memory of RGBA, and three 1024x1024 layers require ~3 Mb, which fits within typical GPU limits [S2, unofficial].
- **Measured Performance:** Not given in the sources for CloudPlane.
- **Strengths:** The method provides a low memory footprint, allows simple integration with existing scene graphs, and supports terrain interaction for depth perception [S2, unofficial].
- **Limitations:** The technique produces uniform color across inner vertices due to tessellation, is limited to 2D noise projection, and requires manual layer ordering [S2, unofficial].
- **When to use:** The method is suitable for real-time simulations with limited resources and overcast or broken cloud conditions [S2, unofficial].
- **When not to use:** The method should not be used when high-fidelity volumetric scattering or complex 3D cloud structures are required [G].

## Background
The CloudPlane technique was developed for the dtCore simulation framework, as documented in a DTIC report [S2, unofficial]. It is designed to integrate with OpenGL-based rendering pipelines, leveraging standard transparency blending [S2, unofficial].

## Sources
[S1] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA427539: Simulating Clouds with Procedural Texturing Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
