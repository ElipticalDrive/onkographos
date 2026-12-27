# Optical Projection and Reflection
## Overview
Optical Projection and Reflection encompasses display systems that form volumetric imagery by directing light through reflective or translucent optical elements, rather than emitting light directly from a volume or scanning a single plane [G]. It is distinguished from [Volumetric Display using Rotating Mirror (VRDM)](2567-volumetric-display-using-rotating-mirror-vrdm.md) by relying on stationary or semi-static optical elements to create volume, and from [Galvanometer Scanner Volume Rendering](5277-galvanometer-scanner-volume-rendering.md) by using reflection/transmission geometry rather than direct beam deflection to form the image [G].
## Shared principles

## Subtopics

### [SliceView](7774-sliceview.md)
SliceView is a volumetric display system that extends the Pepper's Ghost optical illusion to multiple stacked translucent planes, cumulatively giving volume to an initially two-dimensional projection. It creates the illusion of a floating object that occludes the real background behind the display, thereby avoiding the vergence accommodation conflict (VAC) inherent in stereoscopic displays. Unlike mechanically driven mirrors or persistence-of-vision displays that use moving parts, SliceView relies on static stacked planes to create a static 3D volume.

### [Mechanically Driven Mirrors](14032-mechanically-driven-mirrors.md)
Mechanically driven mirrors are beam deflectors used in volumetric displays and holography to steer light beams. They are essentially lossless but suffer from slow response times compared to electro-optic alternatives. They differ from [SliceView](7774-sliceview.md) by using dynamic reflection rather than static semi-reflective layers, and from [Holographic Magnification via Diverging Light](14730-holographic-magnification-via-diverging-light.md) by using physical inertia rather than liquid crystal phase arrays for beam steering [G].

### [Holographic Magnification via Diverging Light](14730-holographic-magnification-via-diverging-light.md)
This method provides a lensless magnification technique for holographic displays by using a diverging point light source to perform coarse beam steering, allowing a hologram to steer light at a finer angle to focus into an image. It solves the problem of achieving wide fields of view (60–100°) without the bulky refractive lenses required by conventional magnification.

### Perspective Projection Backdrop
*   **Definition:** A technique to simulate virtual images (located behind the physical drawing volume) in freespace volumetric displays by projecting content onto a background image plane that moves and rotates to match the viewer's position, creating motion parallax cues consistent with a distant object [S1].
*   **Step:** Define the observer position as a single point $E = (x_0, y_0, z_0)$. Define the 3D image point to be displayed as $X = (x, y, z)$ [S1]. Define the background image plane $P$, typically perpendicular to the line $EO$ where $O$ is the origin [S1].

### Pepper's Cone Display
*   **Definition:** A simple 360° display based on a 360° symmetrical conical semi-reflective surface that reflects an anamorphic image into a real undistorted aerial image [S2]. It has no moving parts [S2].
*   **Step:** 1. Display an anamorphic image. 2. Reflect it off a 360° symmetrical conical semi-reflective surface [S2]. 3. The surface creates a real undistorted aerial image [S2]. 4. As the viewer turns the device, the image changes to offer a 360° interactive view [S2].
*   **Pitfall:** Constrained to a limited number of viewers because only one point of view is displayed at a time [S2].

### Electro-optic Deflector
*   **Definition:** An analog electro-optic deflector using a series arrangement of electro-optic prisms. A light beam is deflected by varying the refractive index of each prism by applying an electric field to its top and bottom electroded faces [S3, unofficial]. Alternating the electro-optic polarity allows all prisms to be excited from a single polarity electric field [S3, unofficial].
*   **Pitfall:** The prism type suffers from high load capacitance, which limits random access times and increases complexity [S3, unofficial].
*   **Number:** Better than 300-spot resolution has been demonstrated in the prism type of electro-optic deflector [S3, unofficial].
*   **Comparison:** Unlike digital electro-optic deflectors which offer discrete beam positioning, this configuration yields an output continuously controllable in position [S3, unofficial].

### Mirascope-based Virtual Image Display
*   **Definition:** A display system combining the optical illusion of the mirascope with a virtual image display to create moving floating images in midair, allowing direct interaction via depth-tracking cameras [S4, unofficial].
*   **Step:** Rendering: A virtual image of a 3D scene is rendered through a half-silvered mirror and spatially aligned with the real world for the viewer [S4, unofficial]. Interaction: Viewers can reach out and touch images using a depth-tracking camera (e.g., Microsoft Kinect) to interact with the spatially aligned 3D virtual world without head-worn hardware [S4, unofficial].
*   **Number:** Frame rate: 15 frames per second. Views: Emulates 192 views [S4, unofficial].

### Volumetric AR Mirror Display
*   **Definition:** A display configuration using a half-mirror to reflect the volumetric image, allowing users to interact with the image while avoiding occlusions caused by physical objects placed in the scene [S5].
*   **Step:** Position users in front of the half-mirror to interact with the volumetric image through its reflection [S5].
*   **Pitfall:** The system displays distorted volumetric images in stationary space because slices are generated at slightly different timings; points intersecting the screen later in the sweep period appear distorted, shifting in the direction of the tracked object's movement [S5].
*   **Comparison:** Unlike existing displays that update based on screen position, this method updates based on the pose of the tracked target, minimizing latency relative to the tracked object [S5].

## Background
The use of perspective projection backdrops to simulate virtual images in optical trap displays was demonstrated in 2021, showing that time-varying projections can create the illusion of depth behind the physical drawing volume [S1]. The Pepper's Cone display concept is based on a 360° symmetrical conical semi-reflective surface that reflects an anamorphic image into a real undistorted aerial image [S2]. It has no moving parts, though it is constrained to a limited number of viewers because only one point of view is displayed at a time [S2]. Electro-optic deflectors, particularly prism-based analog types, have been studied for their ability to provide continuous beam positioning with high resolution (>300 spots), despite challenges with capacitance and response time [S3, unofficial]. The Mirascope-based virtual image display, exemplified by Microsoft's Vermeer system, combines optical illusions with virtual image rendering to allow direct interaction with floating images at 15 fps, emulating 192 views [S4, unofficial]. More recently, Volumetric AR Mirror Displays have been developed to allow interaction with volumetric images through half-mirrors, updating based on tracked object poses to minimize latency [S5].

## Sources
[S1] Simulating virtual images in optical trap displays, https://doi.org/10.1038/s41598-021-86495-6, fetched 2026-10-29
[S2] Multi-user volumetric 360° display based on retro-reflective transparent surfaces, https://doi.org/10.1364/oe.409181, fetched 2026-10-26
[S3] DTIC AD0753438: 3D Volumetric Display Study, https://archive.org/details/DTIC_AD0753438, fetched 2026-10-26 (unofficial)
[S4] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S5] A Low-Latency Volumetric Display and Its Application to an ..., https://dl.acm.org/doi/full/10.1145/3756884.3765980, fetched 2026-10-29
