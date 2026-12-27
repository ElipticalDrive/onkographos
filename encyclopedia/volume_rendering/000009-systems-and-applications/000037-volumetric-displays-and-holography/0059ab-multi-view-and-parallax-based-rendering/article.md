# Multi-View and Parallax-Based Rendering
## Overview
Multi-View and Parallax-Based Rendering generates volumetric 3D images by projecting a discrete set of perspective views onto a display system that directs light to specific spatial locations, creating the illusion of depth without requiring glasses [G]. It solves the problem of displaying continuous volumetric data on planar or limited-depth displays by trading spatial resolution for angular resolution [G]. Unlike [Volumetric Display using Rotating Mirror (VRDM)](2567-volumetric-display-using-rotating-mirror-vrdm.md) which relies on temporal persistence of a moving screen, or [Holographic Computer-Generated Holography (CGH) Calculation](6884-holographic-computer-generated-holography-cgh-calculation.md) which calculates wavefronts, this family decouples the scene into distinct viewpoints and uses optical elements (lenses, barriers, or mirrors) to separate them spatially or temporally [G].

## Shared principles
The core mechanism involves three stages: view generation, optical separation, and display [G].
1.  **View Generation:** The volumetric dataset or 3D scene is rendered from $N$ distinct camera positions [G]. These positions are typically arranged in a circle or grid around the object center [G]. The number of views $N$ determines the angular resolution [G].
2.  **Optical Separation:** An optical element maps each view to a specific direction or spatial region [G].
    *   **Lenticular/Light Field:** Uses a lens array to refract light from different pixels into different angles [G].
    *   **Parallax Barrier:** Uses a mask with slits to block light from reaching wrong viewing zones [G].
    *   **Reflection/Projection:** Uses mirrors or projectors to direct light from specific sources to specific angles [G].
3.  **Display:** The separated views are presented on a screen (LCD, LED, or projected) such that a viewer at a specific position sees only the view intended for that position [G].

## Subtopics

### [Multi-view Lenticular Volume Rendering](6636-multi-view-lenticular-volume-rendering.md)
Multi-view Lenticular Volume Rendering is a two-pass, GPU-accelerated method for generating multiview autostereoscopic images of volumetric datasets for display on lenticular screens. It solves the high computational cost of multiview rendering by decoupling the resolution of individual volume-rendered views from the native LCD grid resolution, allowing dynamic adjustment to maintain interactive frame rates. Unlike previous GPU-based approaches that rendered directly at native LCD resolution, this method buffers individual views in an intermediate texture and composites them in a second pass, leveraging the static nature of subpixel view assignment.

### [Rendering Framework for Autostereoscopic Displays](10780-rendering-framework-for-autostereoscopic-displays.md)
This framework preprocesses a computer-generated hologram (CGH) to generate a set of reconstruction images corresponding to views from a camera rotating around the scene, enabling the display of holograms on autostereoscopic light field displays. It solves the problem of rendering volumetric holographic data on displays that lack continuous depth but offer discrete multi-view parallax. It differs from standard multi-view rendering by operating directly on the holographic aperture data to preserve diffraction effects, rather than rendering geometric primitives.

### [Four-View Hologram Compositor](15796-four-view-hologram-compositor.md)
The Four-View Hologram Compositor is a rendering technique that projects four synchronized perspective views of a 3D scene onto a four-sided acrylic pyramid to create a floating volumetric image via the Pepper's Ghost illusion. It differs from lenticular or light-field systems by using physical reflection parity rather than angular sampling, requiring independent rotation and mirroring of each view to match the geometry of the pyramid's reflective surfaces.

### [Directional Backlight Autostereoscopic Rendering](22651-directional-backlight-autostereoscopic-rendering.md)
Directional Backlight Autostereoscopic Rendering is a technique that uses directional backlight mechanisms and high-speed LCD panels to generate optically distinct viewing regions in a time-multiplexed fashion, providing full resolution for each view. It solves the resolution trade-off inherent in static parallax barriers and lenticular lenses by ensuring that every pixel on the display contributes to a single view at any given instant, rather than being split across multiple views. What sets it apart from its siblings, such as [Multi-view Lenticular Volume Rendering](6636-multi-view-lenticular-volume-rendering.md) and [Rendering Framework for Autostereoscopic Displays](10780-rendering-framework-for-autostereoscopic-displays.md), is the decoupling of view generation from the display surface optics; instead of modulating light at the screen plane, it modulates the *direction* of the backlight source itself, allowing the use of standard LCD panels without complex micro-optic alignment.

### Super-Multiview Display
#### definition
A technique using an extremely large number of views (e.g., 256 or 512) to reduce view switching discontinuity and mitigate accommodation-convergence conflict [S1, unofficial].
#### formula
SMV condition: Light from at least two images from slightly different viewpoints enters the pupil simultaneously [S1, unofficial].
#### parameter
Horizontal interval between views is smaller than the diameter of the human pupil [S1, unofficial]. Human pupil diameter in bright light is approximately 1.5 mm [S1, unofficial]. Human pupil diameter in dim light is approximately 8 mm [S1, unofficial].
#### number
A 2010 prototype with 256 views used 16 LCD panels and 16 projection lenses, with a screen size of 10.3 in (26.16 cm) and a horizontal viewing zone pitch of 1.31 mm [S1, unofficial].
#### comparison
SMV provides smooth motion parallax and may evoke natural accommodation responses, unlike conventional multiview displays which have stepwise motion parallax and accommodation-convergence conflict [S1, unofficial].

### Double Layered Parallax Barrier with Multiprojector Array
#### definition
A multiview 3D display system using multiple projectors, two parallax barrier layers, and a diffuser screen to generate distinct views for different viewer positions [S1, unofficial]. A multiview 3D projector scheme using a double-layered parallax barrier and a multiprojector array to control light rays and viewing directions [S1, unofficial].
#### step
Multiple projectors each generate an image for one specific view [S1, unofficial]. All images are projected onto the first parallax barrier layer [S1, unofficial]. The first barrier layer controls light rays from each projector to a specific position on the diffuser screen [S1, unofficial]. The second barrier layer, having the same pitch and position as the first, controls the viewing directions of the multiview images formed on the diffuser screen [S1, unofficial]. Viewers at different locations see different views [S1, unofficial].

### Frontal Projection with Parallax Barrier
#### definition
An autostereoscopic 3D display using a parallax barrier and passive polarizing components in front of a reflective screen for frontal projection [S1, unofficial].
#### step
Light from the projector passes through a polarizer [S1, unofficial]. The light passes through a parallax barrier to form pixelized images on a polarization-preserving screen [S1, unofficial]. A quarter-wave retarding film is placed between the barrier and the screen to ensure reflected light has the correct polarization direction [S1, unofficial]. Viewers see multiview 3D images coming out from the parallax barrier [S1, unofficial].
#### pitfall
Optical efficiency is low because projected light passes through the parallax barrier twice [S1, unofficial].

### Diffraction-Based Multiview Display
#### definition
A multiview display using diffractive optical elements (DOEs) where adjacent perspective view pixels are grouped into 'jumbo pixels' and directed by small diffraction gratings to respective viewing areas via first-order diffraction [S1, unofficial]. A directional backlight mechanism for SLM screens (e.g., LCD) that uses special grating patterns on a light-guide substrate to scatter collimated light into multiview directions [S1, unofficial].
#### step
Small diffraction gratings are placed in front of each partial pixel [S1, unofficial]. They direct incident light to the respective image’s viewing area using first-order diffraction [S1, unofficial]. Special grating patterns are etched or deposited on a glass or plastic light-guide substrate [S1, unofficial]. The substrate is illuminated by collimated light [S1, unofficial]. Diffractive patterns scatter light out of the substrate, with directions determined by the carefully designed patterns to implement multiview directions [S1, unofficial].
#### parameter
Current prototypes yield images of less than 1.5 in. (3.81 cm) in diameter [S1, unofficial]. Advanced concepts integrate image modulation and diffraction within a single high-resolution SLM [S1, unofficial].
#### number
Experimental results show a 64-view backlight producing 3D images with 88 pixels per inch spatial resolution, full parallax, and a 90° viewing angle [S1, unofficial].

### Holografika: Multiple Projectors + Vertical Diffuser Screen
#### definition
A multiview 3D display using multiple projectors and a holographic screen with a vertical diffuser to generate a sufficient number of views for a 3D effect [S1, unofficial].
#### step
A specially arranged array of micro-displays illuminates a holographic screen [S1, unofficial]. The vertical diffuser scatters light along the vertical axis while leaving horizontal content unaltered [S1, unofficial]. In horizontal cross-section, a viewer sees only one thin slit of images from each projector [S1, unofficial]. These thin slits are mosaicked together to generate one viewing perspective, requiring many projectors to work together [S1, unofficial].
#### parameter
The HoloVizo prototype uses as many as 80 projectors [S1, unofficial]. With mirrors on both sides, it generates up to 200 views [S1, unofficial]. One prototype produces ~80 million voxels (80 views, each at 720p resolution) [S1, unofficial].

### Single-view PBR
#### definition
A baseline rendering method that renders only one view with the single geometry pass PBR algorithm [S2].

## Background
The concept of multi-view rendering for 3D displays originated from the need to provide autostereoscopy without glasses [G]. Early systems used parallax barriers and lenticular lenses [G]. The development of high-speed displays and GPUs enabled more complex multi-view volume rendering [G]. Super-Multiview (SMV) displays were proposed to address the accommodation-convergence conflict inherent in traditional multi-view systems by increasing the number of views to match the human pupil size [S1, unofficial]. Diffractive optical elements and directional backlights have been explored to improve efficiency and resolution [S1, unofficial].

## Sources
[S1] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S2] Multi-view point splatting, https://doi.org/10.1145/1174429.1174479, fetched 2026-11-03
