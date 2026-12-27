# Rotating Rigid Screen with Projector


## Overview
This method generates a volumetric image by rotating a rigid, planar (or slightly curved) reflective or transmissive screen around a central axis while a projector synchronously displays 2D slices onto the screen surface [G]. It solves the problem of displaying true 3D content with full motion parallax without requiring head-tracking glasses, by physically placing light-emitting voxels in 3D space through temporal integration [G]. It is distinguished from [Holographic Defuser Light Field Display](7245-holographic-defuser-light-field-display.md) by using mechanical motion rather than static optics, and from [Rotating Volumetric Display](22105-rotating-volumetric-display.md) by using a flat or simple curved screen rather than a helical surface [G].

## Shared principles
The family relies on the mechanism where a screen rotates around a central axis and a projection system updates the image synchronously with the rotation angle [G].

1. **Coordinate Mapping**: The 3D world coordinates of a voxel are mapped to 2D screen coordinates and a specific frame index corresponding to the rotation angle [G].
2. **Temporal Integration**: The screen speed and frame rate are chosen such that the persistence of vision blends the discrete 2D slices into a continuous 3D volume [G].
3. **Synchronization**: Precise timing between the screen's angular position and the image update is critical [G]. Misalignment between screen position and projected frame index results in Z-depth distortion [G].

## Subtopics

### [2D Full-Color LED Array Rotational Display](7246-2d-full-color-led-array-rotational-display.md)
A volumetric 3D display that generates images within the volume swept by a rotating 2D full-color LED array. It sets itself apart by using a rigid planar LED array rather than a single line or point source, and from [Multi-planar volumetric 3D display](8515-multi-planar-volumetric-3d-display.md) by relying on motion blur persistence rather than discrete stacked planes. Choose this for self-emissive, high-brightness applications where external projection hardware is undesirable.

### [Multi-planar volumetric 3D display](8515-multi-planar-volumetric-3d-display.md)
Multi-planar volumetric 3D display is a rendering technique for volumetric displays that generates true 3D content by physically sweeping a 2D surface (diffuser or screen) at high speed while projecting 2D image slices onto it. It is distinguished from its siblings by its specific implementation of sweeping a physical screen (rotating, oscillating, or translating) to form a stack of spatial images, whereas other methods may use static lenses, oscillating screens with different mechanics, or slit apertures. Choose this for high-resolution, large-scale displays where external projectors are available.

### [Rotating Volumetric Display](22105-rotating-volumetric-display.md)
A Rotating Volumetric Display renders 3D images by sweeping a helical screen surface through space while projecting synchronized 2D slices, creating a continuous volumetric illusion via temporal integration. It differs from linear reciprocating displays by using rotational motion to achieve higher frame rates, though it introduces a central "dead spot" where surface velocity is insufficient for persistence of vision. Choose this when a larger, continuous volume is needed without a central dead zone, accepting the complexity of helical geometry.

## Background
The concept of rotating screen volumetric displays emerged in the early 2000s as a practical alternative to static multi-planar displays [G]. The Perspecta system, developed by Voxon Volumetrics, popularized the use of a rotating screen with a high-speed projector [G]. The technology is used in medical imaging visualization, architectural modeling, and entertainment displays where full parallax is required [G].

## Sources
