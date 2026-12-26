# Holographic Defuser Light Field Display

Also called: Jones et al. holographic rotating diffuser, Jones light-field display, Rotating Screen Light Field Display, Rotating Screen Light Field Display with a High-Speed Projector, USC: Rotating Screen Light Field Display

## Overview
A volumetric display system that generates a 360° horizontal light field by projecting images onto a rotating holographic diffuser screen [S1][S2, unofficial]. Unlike standard rotational swept-screen displays that diffuse light broadly, this method uses a diffuser with specific angular characteristics to reflect light within a narrow 1.25° range, creating distinct viewpoints for multiple users simultaneously [S1][S3, unofficial]. It solves the limitation of occlusion in traditional ghosted volumetric displays, though it remains constrained to content without complex inter-object occlusion [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of $N=288$ pre-rendered 2D images [S1].
*   **Output:** A 360° horizontal light field with 288 distinct viewpoints [S1].

**Data Structures:**
*   **Image Buffer:** A sequence of $N=288$ images [S1]. Each image corresponds to a specific angular sector of the 360° field of view [S1].
*   **Screen Geometry:** A spinning mirror covered by a holographic diffuser material [S2, unofficial].
*   **Diffuser Property:** A reflection profile limited to a total angular range of $1.25^\circ$ [S3, unofficial].

**Steps:**
1.  **Synchronization Setup:** Synchronize the projector's frame update with the angular position of the rotating screen [S3, unofficial].
2.  **Image Selection:** For each projector frame, select the image corresponding to the current viewing angle determined by the screen's rotation [S1].
3.  **Projection:** Project the selected image onto the spinning mirror surface [S2, unofficial].
4.  **Diffusion:** The holographic diffuser reflects the projected light only within the narrow $1.25^\circ$ angular range centered on the specular reflection direction [S3, unofficial].
5.  **Viewpoint Generation:** As the screen rotates, the narrow reflection cone sweeps across the audience, delivering the correct perspective image to each viewer's position [S3, unofficial].
6.  **Temporal Integration:** The screen speed and frame rate are chosen such that persistence of vision blends the discrete 2D slices into a continuous 3D volume [G].

**Formulas:**
*   **Viewpoint Count:** $N = 288$ [S1].
*   **Reflection Range:** The angular width of each viewpoint is determined by the diffuser's reflection range, $\Delta \theta = 1.25^\circ$ [S3, unofficial].

**Parameters:**
*   **Number of Images:** 288 [S1].
*   **Horizontal Field of View:** 360° [S1][S2, unofficial].
*   **Reflection Angle Range:** $1.25^\circ$ [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Occlusion:** The system cannot render occlusion between objects in the scene because the light is diffused into a wide horizontal field of view for all viewers simultaneously [S1]. It is limited to "ghosted content" where objects do not block each other from different viewpoints [S1].
*   **Viewer Position:** Users must be at a specific height and distance from the device to receive the correct viewpoint [S1].
*   **Physical Constraints:** Reliance on rotating parts and scanning mechanisms imposes physical limitations on display volume [S2, unofficial]. Trade-offs between image quality and system complexity/cost often force a sacrifice of 3D image resolution and quality [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_holographic_display(images, rotation_angle_degrees):
    """
    Selects and projects the correct image based on screen rotation.
    
    Args:
        images: List of 288 pre-rendered 2D images.
        rotation_angle_degrees: Current angle of the screen (0-360).
        
    Returns:
        The image to project.
    """
    normalized_angle = rotation_angle_degrees % 360.0
    index = int((normalized_angle / 360.0) * 288) % 288
    return images[index]

def check_diffuser_constraint(viewer_angle_degrees, screen_normal_angle_degrees):
    """
    Checks if a viewer is within the narrow reflection cone.
    
    Args:
        viewer_angle_degrees: Angle of the viewer relative to the screen center.
        screen_normal_angle_degrees: Angle of the screen's surface normal.
        
    Returns:
        True if viewer is in the 1.25 degree reflection cone.
    """
    angle_diff = abs(viewer_angle_degrees - screen_normal_angle_degrees)
    return angle_diff <= 0.625
```

## Subtopics

### Volumetric Display using Rotating Mirror (VRDM)
Uses a physical mirror to sweep a light source [G]. Sets it apart by offering true occlusion [G]. Choose for line-based volumetric rendering [G]. [Link](2567-volumetric-display-using-rotating-mirror-vrdm.md)

### 2D Full-Color LED Array Rotational Display
Uses an array of LEDs on a rotating ring [G]. Sets it apart by simpler hardware without light-field perspective correction [G]. Choose for low-cost rotational displays [G]. [Link](7246-2d-full-color-led-array-rotational-display.md)

### Dynamic Projection Mapping for Rotating Volumetric Display
Projects onto a generic rotating screen [G]. Sets it apart by broad diffusion that limits distinct viewpoints to a single viewer position [G]. Choose for single-viewer swept displays [G]. [Link](7619-dynamic-projection-mapping-for-rotating-volumetric-display.md)

### Multi-planar volumetric 3D display
Uses discrete planes [G]. Sets it apart by lacking continuous 3D depth [G]. Choose for planar volumetric scenes [G]. [Link](8515-multi-planar-volumetric-3d-display.md)

### Oscillating Swept Volume Display
Oscillates rather than rotates [G]. Sets it apart by limited field of view [G]. Choose for constrained rotational ranges [G]. [Link](15668-oscillating-swept-volume-display.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Generates 288 images on a 360° horizontal field of view [S1]. The reflection angle is limited to $1.25^\circ$ [S3, unofficial].
*   **Strengths:** Allows multi-user sharing of the visual experience at a given height and distance [S1]. Provides a true 360° light field with distinct viewpoints [S1][S2, unofficial].
*   **Limitations:** Cannot render occlusion between objects, limiting content to "ghosted" scenes [S1]. Relies on rotating parts and scanning mechanisms, imposing physical limitations on display volume and forcing trade-offs between image quality and system complexity [S2, unofficial].
*   **When to use:** For multi-user 360° displays where occlusion is not critical [S1].
*   **When not to use:** For scenes requiring complex depth interactions or occlusion [S1].

## Background
The system was proposed by Jones et al. to allow multi-user sharing of the visual experience at a given height and distance from the device [S1]. It addresses the limitation of traditional rotational swept-screen displays where broad diffusion prevents distinct viewpoints for multiple users [S1]. The concept builds on earlier work by Joens et al. in 2007, who combined a rotating holographic defuser with a high-speed projector to form multiple viewpoints in 360 degrees [S3, unofficial].

## Sources
[S1] Multi-user volumetric 360° display based on retro-reflective transparent surfaces, https://doi.org/10.1364/oe.409181, fetched 2026-10-26
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
