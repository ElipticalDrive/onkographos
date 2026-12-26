# 3D Cursor

Also called: Cross-hair Cursor, Cross-plane Cursor, virtual cursor

## Overview
A 3D cursor is a direct interaction method specifying X, Y, and Z coordinates for selection [S1, unofficial]. It inserts a hardware-generated, software-controlled cursor into the volume dataset to explore spatial relationships [S2, unofficial]. It differs from [Clipping](1444-clipping.md) and [Cropping](1648-cropping.md) by actively rendering a visible geometric primitive into the volume stream rather than defining data boundaries [S2, unofficial]. It serves as the input foundation for techniques like the [Silk Cursor](8030-silk-cursor.md), [Surface-constrained Cursor](21852-surface-constrained-cursor.md), and [Data Probe Widget](21852-surface-constrained-cursor.md) [S1, unofficial][S3].

## How it works
**Inputs and Outputs:**
* **Input:** User position and orientation from trackers, mice, or haptic interfaces [S1, unofficial][S3][S5].
* **Output:** A rendered 3D cursor primitive blended into the volume image [S2, unofficial][S5].

**Data Structures:**
Cursor parameters control geometry and appearance [S2, unofficial]. The structure includes:
* **Position:** $(x, y, z)$ coordinates in volume space [S1, unofficial].
* **Orientation:** Rotation angles or quaternion defining alignment [S3].
* **Geometry Parameters:** User-definable width and length in each direction [S2, unofficial]. Each X, Y, Z axis component has independent color and thickness [S2, unofficial]. Each axis can be independently enabled [S2, unofficial].

**Steps:**
1. **Input Acquisition:** Read the current position $D$ and orientation from the input device [S5].
2. **Mapping:** Transform device coordinates into volume space coordinates $C$. Standard direct mapping uses $C = D$ [S1, unofficial]. Dynamic Absolute Mapping uses $C = D - (L + V')$ for omnidirectional interaction [S5].
3. **Geometry Generation:** Create primitives based on type. Cross-hair/Cross-plane uses orthogonal lines or planes [S2, unofficial]. Silk Cursor uses a volume cursor with a semi-transparent lining [S1, unofficial]. Spherical Cursor uses a sphere centered at $C$ [S5]. Data Probe uses a pencil-like shape oriented by the widget [S3].
4. **Rendering:** Blend cursor into volume data using alpha-blending [S2, unofficial]. Silk Cursor uses partial occlusion for depth discrimination [S1, unofficial].
5. **Feedback:** Display cursor visually [S2, unofficial]. Data Probe queries volume values and derivatives at the tip and updates the Transfer Function Widget [S3]. Trigger selection on intersection [S1, unofficial].

**Formulas:**
* **Dynamic Absolute Mapping:**
  $$C = D - (L + V')$$
  Where:
  * $C$: Cursor position in volume space.
  * $D$: Position of the input device.
  * $L$: User's location.
  * $V'$: Default vector $V$ rotated by the user's viewing angle.
  * $V$: Default offset between user's location and display origin (calibrated once) [S5].

**Parameters:**
* **Cursor Width/Length:** User-definable in each direction [S2, unofficial].
* **Axis Color/Thickness:** Independent per axis (X, Y, Z) [S2, unofficial].
* **Control-Display Gain:** Typically 1 for direct mapping [S5].
* **Go-Go Threshold:** Non-linear mapping activates when hand extends beyond 2/3 of arm length [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Head Jitter:** In dynamic absolute mapping, slight head movements cause cursor jitter. Solution: Update $L$ only when the cursor leaves the display volume, making the update invisible to the user [S5].
* **Depth Ambiguity:** Standard point cursors suffer from depth ambiguity in 3D. Solutions include Silk Cursor (partial occlusion) or Cross-plane cursors [S1, unofficial][S2, unofficial].
* **Range Limitation:** Standard 3D cursors are limited to arm's length. Solution: Go-Go technique for distant objects [S1, unofficial].
* **Omnidirectional Interaction:** Relative mappings require a clutching mechanism, which is difficult in mid-air. Solution: Dynamic Absolute Mapping relative to user location [S5].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_cursor(input_pos, user_loc, viewing_angle, calibration_vec, display_bounds):
    """
    Updates cursor position using Dynamic Absolute Mapping and handles jitter.
    """
    D = input_pos
    L = user_loc
    V = calibration_vec
    V_prime = rotate_vector_3d(V, viewing_angle)
    C = tuple(D[i] - (L[i] + V_prime[i]) for i in range(3))
    
    # Update user location L only when cursor leaves display volume to prevent jitter [S5]
    if not is_inside_bounds(C, display_bounds):
        L = C
        
    return C, L

def rotate_vector_3d(v, angle):
    """Applies a standard 3D rotation matrix to vector v by angle [G]."""
    c, s = math.cos(angle), math.sin(angle)
    # Rotate around Z-axis as a representative 3D rotation [G]
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])

def is_inside_bounds(pos, bounds):
    """Checks if pos is within axis-aligned bounds [G]."""
    return (bounds[0] <= pos[0] <= bounds[1] and
            bounds[2] <= pos[1] <= bounds[3] and
            bounds[4] <= pos[2] <= bounds[5])

def generate_cursor_geometry(position, cursor_type, params):
    """Generates cursor primitives based on type [S1, unofficial][S2, unofficial][S3][S5]."""
    if cursor_type == 'crosshair':
        # Orthogonal lines/planes for X, Y, Z axes with independent color/thickness [S2, unofficial]
        return [
            {'type': 'line', 'axis': 'x', 'start': position, 'length': params.width_x, 'color': params.color_x, 'thickness': params.thickness_x},
            {'type': 'line', 'axis': 'y', 'start': position, 'length': params.width_y, 'color': params.color_y, 'thickness': params.thickness_y},
            {'type': 'line', 'axis': 'z', 'start': position, 'length': params.width_z, 'color': params.color_z, 'thickness': params.thickness_z}
        ]
    elif cursor_type == 'silk':
        # Volume cursor with a semi-transparent lining for depth discrimination [S1, unofficial]
        return {'type': 'silk_cursor', 'position': position, 'size': params.size, 'opacity': 0.5}
    elif cursor_type == 'sphere':
        # Sphere for zoom preview, radius determines zoom level [S5]
        return {'type': 'sphere', 'position': position, 'radius': params.radius}
    elif cursor_type == 'probe':
        # Pencil-like shape oriented by widget, tip at position [S3]
        return {'type': 'probe', 'position': position, 'orientation': params.orientation}
    else:
        return {'type': 'point', 'position': position}

def render_cursor(geometry, blend_mode='alpha'):
    """Blends cursor geometry into volume data using alpha-blending [S2, unofficial]."""
    # Standard rasterization and blending pipeline [G]
    pass
```

## Subtopics

### [Silk Cursor](8030-silk-cursor.md)
A 3D volume cursor that extends 2D area cursors by using a semi-transparent lining. It solves the ambiguity of target depth relative to the cursor by creating a partial occlusion effect, allowing users to distinguish if a target is in front, inside, or behind the cursor. It is beneficial in both monoscopic and stereoscopic displays.

### [Surface-constrained Cursor](21852-surface-constrained-cursor.md)
Restricts a 2D input device's cursor to the outer surface of a volumetric display enclosure. It solves object selection in 3D space when the user's viewpoint is arbitrary and the display surface is non-planar, adapting standard ray-casting techniques for volumetric environments.

### Data Probe Widget
A 3D widget shaped like a pencil used to point at features in the volume [S3]. It reports its tip's position in volume space and its slider sub-widget's value, linking spatial interaction to transfer function feedback [S3]. Steps: 1. User moves the data probe in volume space [S3]. 2. The widget's tip tracks the point in volume space [S3]. 3. The system queries data value and derivatives at the tip [S3]. 4. These values are displayed in the Transfer Function Widget as a ball [S3]. 5. The eight corners of the voxel containing the query location are also represented as balls connected by edges reflecting spatial connectivity [S3]. Optional hardware: Can be linked to a haptic device such as the SensAble PHANTOM for direct 3D location and orientation input [S3].

### Go-Go Technique
A selection technique enhancing 3D cursor range for distant objects using a non-linear arm-growing metaphor [S1, unofficial]. Steps: For nearby objects, map virtual hand movement directly to real hand movement. When user extends hand further than 2/3 of arm length, mapping becomes non-linear and virtual arm grows to reach remote objects [S1, unofficial].

### Laser Pointer
An optional laser pointer with a red tip used to discuss specific features of a data set, useful for collaborative sessions with multiple scientists [S4, unofficial].

### Dynamic Absolute Mapping
A cursor mapping technique for volumetric displays where the cursor position is defined relative to the user's location to ensure omnidirectional interaction, avoiding the need for a clutching mechanism required by relative mappings [S5]. Steps: Define a default vector V representing the offset between the user's location L and the display origin. Rotate vector V by the user's viewing angle to obtain V', ensuring the offset is appropriate regardless of the user's position around the display [S5]. Calculate cursor position C using the formula $C = D - (L + V')$ with a control-display gain of 1 [S5]. Formula: $C = D - (L + V')$, where $C$ is the cursor position, $D$ is the position of the input device, $L$ is the user's location, and $V'$ is the default vector $V$ rotated by the user's viewing angle [S5]. Parameter: Vector V is manually set by the user via a calibration procedure once at the beginning of use [S5]. Pitfall: Slight head movements cause cursor jitter. This is handled by only updating L when the cursor leaves the display volume, making the update invisible to the user [S5].

### 3D Radial Menu
A popup menu where items are distributed spherically in 3D space, oriented towards the activating user, supporting parallel access for multiple users [S5]. Steps: User presses the right button of their input device to activate the menu. Display a 3D crosshair at the menu center [S5]. Map input device movement directly to the crosshair position [S5]. User moves towards the desired menu item and releases the button to select it [S5]. If the button is released while in the center area, cancel the menu [S5].

### Spherical Zoom Cursor
A zoom tool using a spherical 3D cursor as a preview for the new viewing volume, where the sphere radius determines the zoom level [S5]. Steps: Display a spherical 3D cursor. Control the sphere radius by twisting the input device left (decrease) or right (increase) [S5]. Click the left button to animate the scene to the new zoom level defined by the sphere [S5]. Select the zoom-out tool from the radial menu to display a zooming widget [S5]. Hold the left button and pull away from the display surface to decrease the zoom level [S5]. Center the zoom at the origin of the coordinate system [S5]. Pitfall: When the default minimum zoom level is reached, the model is centered inside the viewing volume [S5]. Comparison: Unlike traditional marquee zooming, the sphere contents indicate the new view before committing [S5].

## Operating characteristics
* **Time Complexity:** $O(1)$ per frame for cursor position update and rendering, assuming fixed geometry generation [G].
* **Memory Complexity:** $O(1)$ for cursor state and parameters [G].
* **Performance:** Hardware-accelerated implementations (e.g., VolumePro vg500 chip) render cursors as hardware-generated, software-controlled primitives [S2, unofficial].
* **Strengths:** Direct manipulation, intuitive spatial mapping, supports collaborative interaction (laser pointer, radial menu) [S1, unofficial][S3][S4, unofficial][S5].
* **Limitations:** Limited range for standard cursors (solved by Go-Go) [S1, unofficial]. Depth ambiguity (solved by Silk/Cross-plane) [S1, unofficial][S2, unofficial]. Jitter from user movement (solved by Dynamic Absolute Mapping) [S5].
* **When to use:** When direct selection or exploration of specific points in 3D volume data is required [S1, unofficial][S3].
* **When not to use:** When large-scale volume manipulation (clipping/cropping) is the primary task, or when precise 2D interaction is needed (use 2D widgets) [G].

## Background
Suggested in the mid-1990s [S1, unofficial]. Key early works include Hinckley et al. (1994), Mine (1995a), and Poupyrev et al. (1996) [S1, unofficial]. Mine distinguished between local and action-at-a-distance interactions [S1, unofficial]. The Silk Cursor was introduced by Zhai et al. (1994) [S1, unofficial]. The VolumePro system implemented a hardware-generated, software-controlled 3D cursor [S2, unofficial]. The Go-Go technique was introduced by Poupyrev (1996) [S1, unofficial]. Dynamic Absolute Mapping and 3D Radial Menus were explored for collaborative volumetric displays [S5].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
[S2] [PDF] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S3] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
[S4] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://vis.computer.org/vis2004contest/brown/, fetched 2026-10-28 (unofficial)
[S5] Collaborative interaction with volumetric displays, https://doi.org/10.1145/1357054.1357118, fetched 2026-10-28
