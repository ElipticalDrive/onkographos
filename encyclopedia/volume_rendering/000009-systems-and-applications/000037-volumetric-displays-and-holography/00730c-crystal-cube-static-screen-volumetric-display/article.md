# Crystal Cube Static Screen Volumetric Display

Also called: 3D Cube, Laser Subsurface Engraving Volumetric Display

## Overview
A static 3D display that creates visible voxels inside a transparent crystal cube (e.g., glass) using Laser Subsurface Engraving (LSE) to form tiny physical cracks at precise $(x, y, z)$ locations [S1, unofficial]. These cracks scatter light omnidirectionally when illuminated by a high-resolution Spatial Light Modulator (SLM), allowing different volumetric 3D images to be displayed by varying the illumination patterns [S1, unofficial]. It is distinguished from sibling methods by having no moving screen, an inherent parallel mechanism for 3D voxel addressing, no blind spots, and no image jitter [S1, unofficial].

## How it works
**Inputs:**
- Target 3D image data (voxel positions and intensities) [G].
- Crystal cube geometry (e.g., $320 \text{ mm} \times 320 \text{ mm} \times 90 \text{ mm}$) [S1, unofficial].

**Outputs:**
- Illumination pattern projected onto the cube by the SLM [S1, unofficial].
- Visible 3D image formed by scattered light from activated voxels [S1, unofficial].

**Data Structures:**
- **Voxel Map:** A 3D grid of boolean flags or intensity values indicating which engraved cracks are to be illuminated [G].
- **SLM Pattern:** A 2D image array corresponding to the SLM's pixel grid, encoding the light rays directed at specific voxels [G].

**Method:**
1. **Voxel Fabrication:** Use LSE to create tiny physical crack points (voxels) within the crystal cube at desired $(x, y, z)$ coordinates [S1, unofficial]. The cracks act as omnidirectional scatterers [S1, unofficial]. Voxel size is approximately $0.02 \text{ mm}$ in diameter [S1, unofficial].
2. **Illumination Path Planning:** Strategically determine voxel locations such that each can be illuminated by a light ray from the SLM [S1, unofficial].
3. **SLM Control:** The SLM engine varies the illumination pattern to activate specific voxels [S1, unofficial]. By controlling which voxels are illuminated, different volumetric 3D images are displayed [S1, unofficial].
4. **Rendering:** Light from the SLM enters the cube, hits the activated cracks, and scatters omnidirectionally, forming visible voxels within the glass volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_crystal_cube(target_voxels, slm_resolution, cube_dimensions):
    """
    Generate SLM illumination pattern for a crystal cube static screen display.
    
    Args:
        target_voxels: List of (x, y, z) coordinates of voxels to activate.
        slm_resolution: Tuple (width, height) of the SLM pixel grid.
        cube_dimensions: Tuple (width, height, depth) of the crystal cube.
        
    Returns:
        slm_pattern: 2D array representing the SLM illumination pattern.
    """
    # Initialize SLM pattern with zeros (no light)
    slm_pattern = [[0.0] * slm_resolution[0] for _ in range(slm_resolution[1])]
    
    # For each target voxel, calculate the required light ray from the SLM
    for voxel in target_voxels:
        # The exact optical mapping from voxel coordinates to SLM pixels is not given in the sources [S1, unofficial].
        # A standard perspective projection is used here to map 3D positions to 2D pixel indices [G].
        u = int(voxel[0] * slm_resolution[0] / cube_dimensions[0])
        v = int(voxel[1] * slm_resolution[1] / cube_dimensions[1])
        
        # Activate the corresponding pixel on the SLM
        if 0 <= u < slm_resolution[0] and 0 <= v < slm_resolution[1]:
            slm_pattern[v][u] = 1.0
            
    return slm_pattern
```

**Parameters:**
- Prototype dimensions: $320 \text{ mm} \times 320 \text{ mm} \times 90 \text{ mm}$ [S1, unofficial].
- Voxel size: $\sim 0.02 \text{ mm}$ in diameter [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Occlusion:** If multiple voxels lie on the same light path from the SLM, earlier voxels may block light from reaching deeper ones [G]. The source notes that voxel locations are "strategically determined" to ensure illumination, but does not specify the algorithm [S1, unofficial].
- **Fabrication Limits:** The number of voxels is limited by the precision of LSE and the ability to address them individually [S1, unofficial].

## Subtopics

### Voxel Array: 3D Transparent Cube with Optical-Fiber Bundles
A variant where the 3D array consists of a stack of 2D pixel elements (voxels) made from optical resin, transparent in their quiescent state [S1, unofficial]. Optical fibers embedded in a glass cube address the 3D voxel arrays, controlled by an SLM [S1, unofficial]. Prototype size: $48 \times 48 \times 12$ voxels [S1, unofficial]. It is chosen when conceptual simplicity and zero moving parts are prioritized over resolution [S1, unofficial]. It links to [Volumetric displays and holography](51-volumetric-displays-and-holography.md). Pitfalls: Fabrication complexity is high; a $1000 \times 1000 \times 1000$ voxel monitor would require 1 billion voxels, which is beyond current manufacturing capability for accurate layout and fiber matching [S1, unofficial]. Additionally, matching the diffraction index of the fiber with the glass fill-in material remains unsolved [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** A solid screen of $320 \text{ mm} \times 320 \text{ mm} \times 90 \text{ mm}$ was built and tested [S1, unofficial].
- **Strengths:** No moving screen; inherent parallel mechanism for 3D voxel addressing; high spatial resolution; easy-to-implement full color display; fine voxel size (submillimeter level); no blind spot in the display volume; display volume can be of arbitrary shape; no need for special viewing glasses; no image jitter associated with moving screens [S1, unofficial].
- **Limitations:** Limited by the fabrication complexity of embedding voxels. The optical-fiber variant suffers from extreme manufacturing challenges and index-matching issues [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
Developed by Nayar and Anand [96] and Geng [97] as a static 3D crystal cube display [S1, unofficial]. The technique uses Laser Subsurface Engraving (LSE) to create tiny dots (voxels) within a block of glass material [S1, unofficial]. A variant using optical-fiber bundles was developed by MacFarlane at the University of Texas, Dallas [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
