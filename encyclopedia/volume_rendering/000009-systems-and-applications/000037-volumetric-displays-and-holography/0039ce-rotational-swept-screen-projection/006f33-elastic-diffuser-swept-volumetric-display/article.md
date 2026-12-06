# Elastic Diffuser Swept Volumetric Display

Also called: Elastic Strip Diffuser Array, FlexiVol, FlexiVol Swept Volumetric Display with Elastic Diffuser

## Overview
The Elastic Diffuser Swept Volumetric Display (FlexiVol) is a reach-through volumetric display that replaces the rigid optical diffuser of a planar swept-screen system with an array of elastic strips [S1, S2]. This modification allows users to physically insert their hands into the display volume to interact with true-3D content without distorting the entire display or risking injury [S1, S2]. It sets itself apart from rigid swept displays by enabling direct haptic interaction and from membrane-based displays by isolating deformation to individual strips, thereby preventing global volume distortion and excessive resistive forces [S1].

## How it works
The system builds on [Rotational Swept-Screen Projection](8589-rotational-swept-screen-projection.md) but replaces the rigid screen with a deformable elastic strip array and integrates a hand-tracking pipeline for interaction [S1, S2].

### Inputs and Outputs
*   **Inputs:** User hand position (from cameras), virtual scene geometry, actuation signal phase [S1, S2].
*   **Outputs:** Projected light pattern on the diffuser, rendered 3D hand model within the volume [S2].

### Data Structures and Layouts

**1. Diffuser Strip Array**
*   **Geometry:** Array of parallel strips [S1].
*   **Strip Dimensions:** Width $w = 20$ mm, Length $L = 200$ mm [S1].
*   **Material:** Elastic bands (selected for best compromise of mechanical, optical, and oscillatory properties among tested materials: projection screens, elastane, latex, silicone) [S1, S2].
*   **Mounting:** Cured or attached to a rigid acrylic sheet with a spacer defining the rest thickness [S1].
*   **Elasticity:** Maximum elongation $\Delta L_{max} = 50$ mm (from rest length 185 mm to 235 mm) [S1]. This limit approximates finger push depth on a $190 \times 190 \times 80$ mm volume and prevents irreversible plastic deformation [S1].

**2. Hand Tracking Coordinates**
*   **Source:** Two webcams capturing the interaction space [S2].
*   **Processing:** Video streams processed via MediaPipe for keypoint detection [S2].
*   **Transformation:** 2D image coordinates triangulated and transformed into the volumetric display's 3D coordinate system [S2].
*   **Transmission:** Coordinates sent via UDP to the display rendering software [S2].

**3. Projected Image Buffer**
*   **Format:** 24-bit RGB image [S2].
*   **Content Packing:** Multiple temporal slices are combined into a single spatial frame [S2].
    *   Example: 24 slices with binary color encoding are packed into one 24-bit RGB frame [S2].
*   **Interface:** HDMI or Display Port [S2].

### Numbered Steps

1.  **Fabric Preparation:** Laser-cut elastic materials into $200 \times 20$ mm strips along the elastic dimension [S1]. For curable materials (e.g., silicone), cure sheets of 0.8 mm thickness on an acrylic base with a spacer [S1].
2.  **Hand Tracking & Triangulation:** Capture video from two webcams [S2]. Process streams using MediaPipe to extract hand keypoints [S2]. Triangulate 3D hand position from the two camera views [S2].
3.  **Coordinate Transformation:** Transform the triangulated hand coordinates from the camera frame to the volumetric display's world coordinate system [S2].
4.  **Synchronization Sampling:** Sample the actuation signal phase (e.g., from a 15 Hz sinusoidal driver) at the start of each projector frame to extrapolate the diffuser's instantaneous position [S2].
5.  **Slice Rendering:** Render the virtual scene slices corresponding to the diffuser's current position [S2]. If using binary color projection, reduce color information to binary patterns to multiply effective frame rate [S2].
6.  **Image Packing:** Pack the rendered slices into a single 24-bit RGB image [S2]. For example, pack 24 binary slices into the R, G, and B channels [S2].
7.  **Projection:** Send the packed image to the high-frame-rate projector (e.g., Voxon VX1) [S2].
8.  **Hand Visualization:** Render the user's hand as a 3D object within the volume, spatially aligned with the virtual content using the transformed coordinates [S2].
9.  **Interaction Processing:**
    *   **Navigation:** Detect alternate swiping gestures on oscillating bands [S2]. If 4 index/middle finger switches are detected, move the camera/environment based on hand orientation [S2]. Wrap environment at limits for infinite exploration [S2].
    *   **Touch/Selection:** Detect contact between hand and virtual objects [S2]. Trigger events (e.g., bells ringing, balloons popping) [S2].
    *   **Rotation:** Detect grasp (thumb + index/middle) [S2]. Rotate object based on hand orientation change [S2].
    *   **Deformation:** Detect push on deformable objects [S2]. Apply deformation up to a threshold, then split object (e.g., mushrooms popping) [S2].
    *   **Avoidance/Capture:** For dynamic objects (e.g., fish), calculate distance to hand [S2]. Move object away faster as distance decreases [S2]. If touched and hand stops, trigger interaction animation [S2].

### Formulas

**Projector Frame Rate Requirement**
The required projector operating frequency $f_{proj}$ is determined by the number of slices $N_{slices}$ and the sweep frame rate $f_{sweep}$:
$$ f_{proj} = N_{slices} \times f_{sweep} $$
*   Example: 100 slices at 30 Hz sweep requires 3000 Hz projector operation [S2].

**Effective Frame Rate with Binary Color**
When using binary pattern multiplication, the effective frame rate $f_{eff}$ is:
$$ f_{eff} = f_{proj} \times N_{bitplanes} $$
*   Example: Voxon VX1 at 120 Hz with 24-bit color projects binary patterns at 2880 Hz [S2].

**Strip Deformation Approximation**
The deformation of a single strip can be approximated by a sinusoid or parabola, unlike 2D membrane deformation which is complex and global [S1].

### Parameters and Typical Values

*   **Strip Width:** 20 mm [S1]. Chosen to match finger width. Smaller strips cause optical discontinuities; larger strips behave like membranes [S1].
*   **Rest Length:** 185 mm [S1].
*   **Max Elongation:** 50 mm (Total length 235 mm) [S1].
*   **Display Volume:** $190 \times 190 \times 80$ mm [S1].
*   **Projector:** Voxon VX1 (DLP) [S2].
*   **Actuation Signal:** 15 Hz sinusoidal [S1].
*   **Projector VSync:** 120 Hz [S1].
*   **Slices:** 192 slices at 15 Hz sweep (2880 Hz effective) [S2].
*   **Resolution:** 980x720 px (at 15 Hz) or 1280x800 px (at 120 Hz binary) [S2].

### Edge Cases and Pitfalls

*   **Optical Discontinuities:** Using strips narrower than 20 mm creates visible gaps or artifacts between strips [S1].
*   **Plastic Deformation:** Exceeding the 50 mm elongation limit causes irreversible damage to the elastic material [S1].
*   **Synchronization Drift:** Even with matched frequencies, drift occurs [S2]. The rendering system must sample the actuation signal phase every frame to extrapolate position [S2].
*   **Force Feedback:** Membranes exert high anisotropic forces on fingers; strips mitigate this but still require careful material selection to avoid discomfort [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# FlexiVol Interaction and Rendering Loop
import math

def main_loop():
    # Initialization
    strip_width = 20.0  # mm
    strip_length = 200.0  # mm
    max_elongation = 50.0  # mm
    rest_length = 185.0  # mm
    num_slices = 24
    bitplanes = 24
    vsync_freq = 120.0  # Hz
    actuation_freq = 15.0  # Hz
    display_volume = (190.0, 190.0, 80.0)  # mm

    # Synchronization setup
    actuation_phase = 0.0
    frame_dt = 1.0 / vsync_freq

    while True:
        # 1. Hand Tracking
        # Standard computer vision pipeline to extract keypoints from two webcam streams
        hand_keypoints = triangulate_2d_cameras_to_keypoints()
        if hand_keypoints is not None:
            # Standard triangulation from two 2D camera views
            hand_pos_3d = triangulate_2d_to_3d(hand_keypoints)
            # Standard coordinate transformation matrix multiplication
            hand_pos_3d = transform_to_display_coords(hand_pos_3d)
        else:
            hand_pos_3d = None

        # 2. Synchronization
        # Sample actuation signal phase at start of each frame
        actuation_phase = (actuation_phase + actuation_freq * frame_dt) % 1.0
        # Extrapolate diffuser position from phase
        diffuser_position = extrapolate_diffuser_pos(actuation_phase, rest_length, max_elongation)

        # 3. Interaction Logic
        interaction_events = []
        if hand_pos_3d is not None:
            # Navigation: Alternate swiping detection
            if detect_alternate_swipe(hand_keypoints):
                nav_delta = calculate_orientation_change(hand_keypoints)
                navigate_scene(nav_delta)

            # Touch/Selection
            for obj in scene_objects:
                if is_touching(hand_pos_3d, obj):
                    trigger_event(obj, "touch")

            # Rotation
            if is_grasping(hand_keypoints):
                rotation_delta = calculate_grasp_rotation(hand_keypoints)
                rotate_active_object(rotation_delta)

            # Deformation
            for obj in deformable_objects:
                if is_pushing(hand_pos_3d, obj):
                    deformation = apply_push(hand_pos_3d, obj)
                    if deformation > deformation_threshold:
                        split_object(obj)

            # Dynamic Object Interaction (Fish)
            for fish in fish_objects:
                dist = distance(hand_pos_3d, fish.pos)
                if dist < avoidance_radius:
                    fish.avoid(hand_pos_3d, dist)
                elif is_touching(hand_pos_3d, fish) and is_hand_still(hand_keypoints):
                    fish.interact()

        # 4. Rendering
        # Render slices based on diffuser position
        slices = render_slices(diffuser_position)

        # Pack slices into binary color image
        # Example: 24 slices packed into 24-bit RGB
        packed_image = pack_slices_into_rgb(slices, num_slices, bitplanes)

        # 5. Projection
        send_to_projector(packed_image)

        # 6. Hand Visualization
        if hand_pos_3d is not None:
            render_hand_model(hand_pos_3d)

# Helper functions (standard operations)
def triangulate_2d_cameras_to_keypoints():
    # Standard computer vision pipeline to extract keypoints from two webcam streams
    return None

def triangulate_2d_to_3d(keypoints):
    # Standard triangulation from two 2D camera views
    return (0.0, 0.0, 0.0)

def transform_to_display_coords(pos_3d):
    # Standard coordinate transformation matrix multiplication
    return pos_3d

def extrapolate_diffuser_pos(phase, rest, max_elong):
    # Map phase to physical displacement along oscillation axis
    return rest + max_elong * math.sin(2 * math.pi * phase)

def detect_alternate_swipe(keypoints):
    # Check for alternating index/middle finger switches
    return False

def calculate_orientation_change(keypoints):
    # Compute orientation delta from hand pose
    return (0.0, 0.0, 0.0)

def is_touching(hand_pos, obj):
    # Standard distance check against object bounds
    return False

def trigger_event(obj, event_type):
    # Execute event logic
    pass

def is_grasping(keypoints):
    # Check thumb and index/middle finger proximity
    return False

def calculate_grasp_rotation(keypoints):
    # Compute rotation delta from grasp pose
    return (0.0, 0.0, 0.0)

def is_pushing(hand_pos, obj):
    # Check if hand penetrates object surface
    return False

def apply_push(hand_pos, obj):
    # Calculate deformation magnitude
    return 0.0

def split_object(obj):
    # Create multiple smaller objects
    pass

def distance(pos1, pos2):
    return math.sqrt(sum((a-b)**2 for a, b in zip(pos1, pos2)))

def is_hand_still(keypoints):
    # Check if keypoints haven't changed significantly
    return True

def render_slices(position):
    # Generate 2D slices for the current diffuser position
    return []

def pack_slices_into_rgb(slices, num_slices, bitplanes):
    # Interleave slice bitplanes into a single 24-bit RGB frame
    return bytearray(num_slices * 1280 * 800 * 3)

def send_to_projector(image):
    # Send frame via HDMI/DisplayPort
    pass

def render_hand_model(pos_3d):
    # Render 3D hand mesh at position
    pass
```

## Subtopics

### Holographic Defuser Light Field Display
Generates a light field using holographic principles rather than mechanical swept scanning [G]. Choose when optical light-field reconstruction is preferred over temporal integration [G]. [Link](7245-holographic-defuser-light-field-display.md)

### Cathode Ray Volumetric Display
Uses electron beams scanning phosphor screens to emit light directly [G]. Choose when emissive volume rendering is required, though it lacks reach-through interaction [G]. [Link](7311-cathode-ray-volumetric-display.md)

### Seelinder
Employs a distinct optical path and interaction model compared to swept displays [G]. Choose for specific non-swept volumetric applications [G]. [Link](7312-seelinder.md)

### Dynamic Projection Mapping for Rotating Volumetric Display
Applies projection mapping techniques to rotating screens, typically using rigid diffusers [G]. Choose when rotating rigid screens are preferred over oscillating strips [G]. [Link](7619-dynamic-projection-mapping-for-rotating-volumetric-display.md)

### Oscillating Diffuser Volumometric Display
Uses mechanical oscillation instead of continuous rotation, often with rigid diffusers [G]. Choose when oscillatory motion is mechanically simpler than rotation [G]. [Link](13163-oscillating-diffuser-volumetric-display.md)

### Radial Multiview Three-Dimensional Display
Synthesizes multiple discrete viewpoints rather than temporal slicing on a single screen [G]. Choose when multi-view parallax is prioritized over continuous volume rendering [G]. [Link](20670-radial-multiview-three-dimensional-display.md)

### Viewpoint-surrounding Hemisphere System
Projects onto a hemisphere screen, altering form factor and interaction space [G]. Choose when immersive surround viewing is required [G]. [Link](21572-viewpoint-surrounding-hemisphere-system.md)

### Rotating Rigid Screen with Projector
The base parent method using a non-deformable screen [G]. Choose when reach-through interaction is unnecessary [G]. [Link](22705-rotating-rigid-screen-with-rotating-volumetric-display.md)

## Operating characteristics

*   **Time Complexity:** Rendering scales linearly with the number of slices $N_{slices}$ [G]. Hand tracking requires constant time per frame but demands significant CPU/GPU resources for MediaPipe processing [G].
*   **Memory Complexity:** Scales proportionally to the number of slices and image resolution [G].
*   **Performance:** The Voxon VX1 projector handles up to 2880 Hz effective frame rate with binary color projection [S2].
*   **Strengths:** Enables direct reach-through interaction; isolates deformation to local areas; avoids global volume distortion; safe for users [S1, S2].
*   **Limitations:** Optical discontinuities between strips; limited deformation range (50 mm); requires precise synchronization; complex interaction logic for dynamic objects [S1, S2].
*   **When to Use:** Applications requiring direct physical interaction with 3D content, such as education, training, or playful exploration [S2].
*   **When Not to Use:** Applications requiring high optical uniformity without strip artifacts, or where large-scale deformation of the display volume is needed [S1].

## Background

The Elastic Diffuser Swept Volumetric Display, known as FlexiVol, was introduced to address the lack of direct interaction in traditional swept volumetric displays, which use rigid diffusers [S1, S2]. The concept was developed by researchers presenting at CHI EA '26 in Barcelona, Spain [S2]. The work builds on previous swept volumetric display technologies, replacing the rigid screen with an array of elastic strips to enable "come-and-interact" scenarios [S2]. The design choice of strips over membranes was driven by the need to prevent global volume distortion and excessive resistive forces on the user's fingers [S1].

## Sources

[S1] FlexiVol: a Volumetric Display with an Elastic Diffuser to Enable Reach-Through Interaction, https://doi.org/10.1145/3706598.3714315, fetched 2026-10-26
[S2] Direct Interaction with a Reach-through Volumetric Display that uses an Elastic Diffuser, https://doi.org/10.1145/3772363.3799374, fetched 2026-10-29
