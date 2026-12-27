# SliceView

Also called: On-Stage Holographic Telepresence, Pepper's Ghost volumetric extension, Pepper's ghost display, Pepper's ghost effect

## Overview
SliceView is a volumetric display system that extends the Pepper's Ghost optical illusion to multiple stacked translucent planes, cumulatively giving volume to an initially two-dimensional projection [S2]. It creates the illusion of a floating object that occludes the real background behind the display, thereby avoiding the vergence accommodation conflict (VAC) inherent in stereoscopic displays [S1]. Unlike mechanically driven mirrors or persistence-of-vision displays that use moving parts, SliceView relies on static stacked planes to create a static 3D volume [S2].

## How it works
SliceView operates by projecting images onto a series of semi-reflective or translucent surfaces arranged at different depths [S2]. The core mechanism builds on the parent [Optical Projection and Reflection](13850-optical-projection-and-reflection.md), where a display source emits light that strikes a translucent surface, reflecting a portion toward the viewer while transmitting the remainder [G].

### Inputs and Outputs
*   **Inputs:**
    *   Viewer position $E = (x_0, y_0, z_0)$ [S1].
    *   A set of $N$ layers, where each layer $i$ has a depth $z_i$, a reflection coefficient $R_i$, a transmission coefficient $T_i$, and a 2D image content $I_i$ [S2].
*   **Outputs:**
    *   A perceived 3D volume where images appear to float in space, occluding the real background [S1].

### Data Structures
The system manages a list of layers. Each layer $i$ is defined by:
*   `z`: The depth coordinate of the layer plane.
*   `R`: The reflection coefficient of the surface at this depth.
*   `T`: The transmission coefficient of the surface at this depth.
*   `image`: A 2D array representing the content to be displayed on this layer.

### Rendering Steps
1.  **Image Preparation:** Prepare 2D images for each layer. To create the "floating" effect, images must be surrounded by a black background [S1][S3, unofficial].
2.  **Perspective Projection:** The system applies a perspective projection matrix $S$ to map image points relative to the viewer's position $E$ [S1].
3.  **Display Emission:** The prepared images are driven to the respective display sources positioned behind each translucent plane [G].
4.  **Optical Superposition:** Light from each display source strikes its respective translucent surface, where a portion is reflected toward the viewer while the remainder is transmitted [G].
5.  **Perception:** The viewer sees the superimposed reflected images. The high contrast between the bright projected image and the dark background (or transmitted background) creates the perception of volume and occlusion [S1].

### Formulas
**Contrast and Occlusion:**
The perception of the floating volume relies on high contrast between the projected image intensity $I_{img}$ and the real background intensity $I_{bg}$ [G]. The contrast $C$ at the boundary is defined as:
$$ C = \frac{I_{img} - I_{bg}}{I_{img} + I_{bg}} $$
High contrast (bright image, dark background) is essential for the "floating" effect [S1].

**Perspective Projection:**
The system uses a projection matrix $S$ to map image points relative to the viewer's position $E$ [S1]. For an observer at point $E = (x_0, y_0, z_0)$ and an image point $X = (x, y, z)$, the perspective projection onto a plane $P$ (perpendicular to the line $EO$, where $O$ is the origin) is governed by the matrix $S$:
$$ S = \begin{bmatrix} -r^2 & r^2 x_0 & 0 & 0 \\ -r x_0 z_0 & -r y_0 z_0 & r \rho^2 & 0 \\ 0 & 0 & 0 & r \rho \\ -\rho x_0 & -\rho y_0 & -\rho z_0 & r \rho \end{bmatrix} $$
where:
$$ r = \frac{1}{\sqrt{x_0^2 + y_0^2 + z_0^2}} $$
$$ \rho = \frac{1}{\sqrt{x_0^2 + y_0^2}} $$
[S1]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_sliceview(viewer_pos, layers, display_params):
    """
    Render the SliceView volumetric display.
    
    Args:
        viewer_pos: Tuple (x0, y0, z0) representing viewer position E.
        layers: List of dicts, each containing:
            - 'image': 2D numpy array of the layer's content.
            - 'z': Depth of the layer.
            - 'R': Reflection coefficient.
            - 'T': Transmission coefficient.
        display_params: Dict containing optical parameters.
        
    Returns:
        None (displays images to respective layers)
    """
    x0, y0, z0 = viewer_pos
    
    # Calculate projection matrix components
    r = 1.0 / math.sqrt(x0**2 + y0**2 + z0**2)
    rho = 1.0 / math.sqrt(x0**2 + y0**2)
    
    # Construct projection matrix S
    S = [
        [-r**2, r**2 * x0, 0, 0],
        [-r * x0 * z0, -r * y0 * z0, r * rho**2, 0],
        [0, 0, 0, r * rho],
        [-rho * x0, -rho * y0, -rho * z0, r * rho]
    ]
    
    for layer in layers:
        image = layer['image']
        z = layer['z']
        R = layer['R']
        T = layer['T']
        
        # Apply perspective projection to the image based on viewer position.
        # Sources do not specify the image warping algorithm; typically involves inverse mapping using the projection matrix [G].
        projected_image = image 
        
        # Display the projected image on the layer's display source.
        # Sources do not specify hardware emission control; typically involves driving the display panel with the projected image buffer [G].
        pass
```

### Parameters and Edge Cases
*   **Layer Thickness:** Evaluated alongside light reflection and transmission properties to optimize image quality; exact value not specified [S2].
*   **Black Background:** Images must be surrounded by a black background to ensure the virtual object occludes the real background effectively [S1].
*   **Vergence Accommodation Conflict (VAC):** SliceView avoids VAC because the virtual object and real background are at different optical distances, and the image is a reflection rather than a focused 2D plane in the same way as stereoscopic solutions [S1].
*   **Depth Cues:** The system does not evoke physical depth cues; the 2D images cannot provide true 3D sensation, relying instead on psychological depth cues from floating 2D monocular images [S3, unofficial].

## Subtopics

### Transparent Retro-Reflective Surface Display
A 360° volumetric display based on a transparent projection surface made of sparse cube corner distribution [S1]. It derives from the Pepper's Ghost configuration but uses a transparent retro-reflective surface to project a real image, avoiding the need for a display panel above the device [S1]. The surface reflects the image towards the viewer while remaining transparent, and the image seen through the semi-reflective surface seems to float if surrounded by a black background [S1]. Compared to classical Pepper's Ghost design, this solution avoids the presence of a display panel above the device and presents a brighter image [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Avoids vergence accommodation conflict (VAC) between the virtual object and the real background [S1]. It is a simple and cheap system that produces impressive effects [S1]. The transparent retro-reflective variant presents a brighter image and avoids the need for a display panel above the device [S1].
*   **Limitations:** Does not evoke physical depth cues; the 2D images cannot provide true 3D sensation, relying instead on psychological depth cues from floating 2D monocular images [S3, unofficial]. It is not a true holographic or volumetric display [S3, unofficial].
*   **When to use:** When a simple, low-cost volumetric illusion is needed for telepresence, data visualization, or entertainment, and VAC avoidance is critical [S1, S2].
*   **When not to use:** When true physical depth cues or high-fidelity volumetric rendering are required [S3, unofficial].

## Background
SliceView was developed as a research project to create a reach-through display for direct manipulation of 3D content [S2]. It extends the optical illusion known as "Pepper's Ghost" to multiple planes [S2]. The concept was implemented as a layer-based painting tool, a retro-gaming platform, a text overlaying media player for subtitles, a browser-based 3D scene renderer, and a volumetric data visualizer [S2]. A technical evaluation of light reflection, light transmission, and layer thickness was conducted, and user studies compared SliceView with a commercial lightfield display [S2].

The underlying Pepper's Ghost effect is an elementary system that produces a virtual image from a display by reflection on a semi-reflective surface [S1]. It has been used in commercial products like Holusion in France and Realfiction in Denmark [S1]. The transparent retro-reflective surface variant was developed in a laboratory and presented to the public during a symposium [S1].

## Sources
[S1] Multi-user volumetric 360° display based on retro-reflective transparent surfaces, https://doi.org/10.1364/oe.409181, fetched 2026-10-26
[S2] Volumetric Reach-through Displays for Direct Manipulation of 3D Content, https://doi.org/10.1145/3380867.3427410, fetched 2026-10-26
[S3] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
