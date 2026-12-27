# Radial Multiview Three-Dimensional Display

Also called: Perspecta display, Theta Parallax Only (TPO) display, circular display

## Overview
The Radial Multiview Three-Dimensional Display creates opaque 3D imagery by projecting a sequence of 2D views onto a rotating optical diffuser screen, rather than volumetric slices [S1, unofficial]. Unlike prior art omnidirectional volumetric displays that produce transparent imagery due to superimposition, this method uses an exit pupil with a limited horizontal viewing angle to render opaque features within specific viewing zones [S1, unofficial]. It builds on [Rotational Swept-Screen Projection](8589-rotational-swept-screen-projection.md) by defining the content as angular views rather than spatial slices [S1, unofficial].

## How it works
**Inputs:** A 3D scene dataset rendered as a sequence of 2D images corresponding to distinct angular sectors (viewing zones) around the scene [S1, unofficial].
**Outputs:** A perceived 3D volume with opaque features visible from specific horizontal angles [S1, unofficial].

**Data Structures:**
The scene is represented as a sequence of $N$ 2D images. The exact value of $N$ and the image resolution are not given in the sources for the present invention, though prior art implementations used 198 radially disposed slices with 768x768 voxels per slice [S1, unofficial].

**Hardware Layout:**
1. A stationary Digital Micromirror Device (DMD) projector (8) [S1, unofficial].
2. A rotating assembly ("cake pan" 5) containing relay mirrors (6, 7), an isotropic diffuser screen (4), and optionally a Fresnel lens (2) [S1, unofficial].
3. A clear protective dome (22), which is optional [S1, unofficial].

**Steps:**
1. **Scene Rendering:** Generate a sequence of 2D images by rendering the 3D scene from an inward-facing camera or algorithm located on a circular track around the scene [S1, unofficial].
2. **Projection:** The stationary DMD projector illuminates the relay mirrors [S1, unofficial].
3. **Rotation:** The cake pan rotates the relay mirrors, diffuser, and Fresnel lens together at a speed of 600–1000 rpm [S1, unofficial].
4. **Sweeping:** The relay mirrors direct the projected 2D images onto the rotating diffuser screen, sweeping them through space [S1, unofficial].
5. **Temporal Integration:** The human eye's persistence of vision blends the discrete 2D views into a unified 3D scene [G].
6. **Viewing:** The user perceives opaque 3D imagery within the exit pupil's limited horizontal viewing angle [S1, unofficial].

**Pitfalls:**
*   **Transparency vs. Opacity:** Prior art displays with omnidirectional diffusers cannot render opaque features because light from a voxel enters the eye from multiple angles simultaneously [S1, unofficial]. This method avoids this by restricting the horizontal viewing angle [S1, unofficial].
*   **Synchronization:** Precise timing between the screen's angular position and the image update is critical. Misalignment between screen position and projected frame index results in Z-depth distortion [G].

## Operating characteristics
*   **Rotation Speed:** 600–1000 rpm [S1, unofficial].
*   **Resolution:** Not given in the sources for the present method. Prior art used 198 radially disposed slices with 768x768 voxels per slice [S1, unofficial].
*   **Parallax:** Full parallax is generated, but opacity is restricted to specific viewing zones defined by the exit pupil [S1, unofficial].
*   **Strengths:** Creates high-resolution, opaque 3D imagery with full parallax, overcoming the transparency limitation of omnidirectional diffusers [S1, unofficial].
*   **Limitations:** Requires precise synchronization between the stationary projector and the rotating screen [G].

## Background
The Perspecta display is described in US Pat. No. 6,554,430. The present application (US 7,277,226 B2) claims priority to US provisional application 60/537,116, filed Jan. 16, 2004 [S1, unofficial]. It was developed by Actuality Systems, Inc. [S1, unofficial].

## Sources
[S1] Radial multiview three-dimensional displays, https://patentimages.storage.googleapis.com/5a/3b/81/9ecbbb08639eaa/US7277226B2.pdf, fetched 2026-10-26 (unofficial)
