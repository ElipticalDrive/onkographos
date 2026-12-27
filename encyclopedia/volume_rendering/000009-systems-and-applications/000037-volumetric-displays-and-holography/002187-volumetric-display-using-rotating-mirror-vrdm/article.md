# Volumetric Display using Rotating Mirror (VRDM)
Also called: Rotating Mirror Volumetric Display, Volumetric Display using Rotating Mirror (vdrm) optical simulation & encoding, vdrm optical simulation & encoding
## Overview
VRDM is a volumetric display technique that projects 3D voxel data onto a rotating mirror surface, viewed through surrounding static LED screens [S1, unofficial]. It solves the problem of generating real-time volumetric imagery by mapping 3D coordinates to 2D screen pixels per rotation angle using analytical mirror reflection matrices, avoiding per-pixel ray tracing loops [S1, unofficial]. It differs from standard ray marching by using analytical mirror reflection matrices to project 3D points directly to 2D screen coordinates per rotation angle, avoiding per-pixel ray tracing loops [S1, unofficial].
## How it works
**Inputs:** 3D voxel grid (implicit or explicit), rotation angle $\theta$, mirror offset $d$, screen geometry [S1, unofficial].
**Outputs:** Frame buffer for surrounding LED screens, indexed by screen ID, row, and pixel column [S1, unofficial].

**Data Structures:**
*   `AngleImage`: Contiguous memory block [S1, unofficial].
    *   Bytes 0-3: `u32` angle (encoded index) [S1, unofficial].
    *   Bytes 4-771: 192 rows of `RGBH` arrays (4 bytes each) [S1, unofficial]. Each row stores `R` (u8), `G` (u8), `B` (u8), `H` (u8, representing depth/address) [S1, unofficial]. Note: The source code defines `W_PIXELS = 64`, while the layout note specifies 192 rows, indicating a configuration or hardcoded constant difference in the simulation [S1, unofficial].
*   `ScreenLinePixels`: Array of `W_PIXELS` (64) optional pixel colors [S1, unofficial].
*   `ScreenLineAddr`: Struct containing `screen_idx` (usize) and `addr` (u32, depth) [S1, unofficial].

**Parameters:**
*   `W_PIXELS`: 64 (horizontal resolution per screen line) [S1, unofficial].
*   `H_PIXELS`: 40 (vertical resolution/depth slices) [S1, unofficial].
*   `MIRROR_OFFSET`: $f32 = 1.0$ per source notes, but $f32 = \sqrt{2} \approx 1.414$ per source code (`std::f32::consts::SQRT_2`) [S1, unofficial]. Implementation should use the code value.
*   `SCREEN_OFFSET`: $f32 = 0.25$ per source notes, but $f32 = 0.05$ per source code [S1, unofficial].
*   `SCREEN_Z_OFFSET`: $f32 = -1.0 + \text{SCREEN\_OFFSET}$ [S1, unofficial].
*   `SCREEN_Y_OFFSET`: $f32 = -1.0 + \text{SCREEN\_OFFSET}$ [S1, unofficial].
*   `NUM_SCREENS`: 3 [S1, unofficial].
*   `TOTAL_ANGLES`: $W\_PIXELS \times 8 = 512$ [S1, unofficial].

**Steps:**
1.  **Generate Pyramid Surface:** Define the virtual mirror surface geometry [S1, unofficial]. For each pixel $(x, y)$ in a $W\_PIXELS \times W\_PIXELS$ grid centered at origin:
    *   Compute $r = W\_PIXELS / 2$ [S1, unofficial].
    *   Compute height metric $h = |x - r| + |y - r|$ [S1, unofficial].
    *   If $h \ge H\_PIXELS$, skip [S1, unofficial].
    *   Compute $z = H\_PIXELS - 1 - h$ [S1, unofficial].
    *   Assign color based on quadrant relative to center $(r, r)$:
        *   $x \ge r, y \ge r$: Gray [S1, unofficial].
        *   $x < r, y \ge r$: Red [S1, unofficial].
        *   $x < r, y < r$: Green [S1, unofficial].
        *   $x \ge r, y < r$: Magenta [S1, unofficial].
    *   This creates a half-pyramid shape representing the mirror's reflective area [S1, unofficial].
2.  **Mirror Reflection Matrix:** Construct the homogeneous transformation matrix $M$ for a mirror rotated by angle $\theta$ with offset $d$ [S1, unofficial].
    *   Let $s = \sin(\theta)$, $c = \cos(\theta)$ [S1, unofficial].
    *   $$ M = \begin{bmatrix} s^2 - c^2 & -2sc & 0 & 0 \\ -2sc & c^2 - s^2 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 2dc & 2ds & 0 & 1 \end{bmatrix} $$ [S1, unofficial].
    *   The source code implements this with negative sine/cosine inputs for specific coordinate conventions, effectively rotating the frame [S1, unofficial].
3.  **Transform 3D Points:** For each voxel $(x, y, z)$ in the volume:
    *   Apply 2D rotation matrix to $(x, y)$ to align with the current rotation angle [S1, unofficial].
    *   Apply a fixed 45-degree rotation matrix to $(y, z)$ coordinates to align the volume with the mirror plane's local coordinate system [S1, unofficial].
    *   Transform the point using $M$ to get screen coordinates [S1, unofficial].
4.  **Encode and Output:** Iterate through the angle map (0 to `TOTAL_ANGLES`) [S1, unofficial]. For each angle, initialize a `pixels` array [S1, unofficial]. For each projected pixel from the volume:
    *   Unpack RGBA [S1, unofficial].
    *   If alpha channel is zero (`rgba & 0xFFFF_FF00 == 0`), force z-depth to 0 to prevent transparent voxel artifacts [S1, unofficial].
    *   Compute screen address/depth `p.addr` [S1, unofficial].
    *   Store `[r, g, b, p.addr as u8]` [S1, unofficial].
    *   **Depth Sorting:** If a pixel already exists at this screen location, keep the one with the smaller `p.addr` (closest depth to viewer/mirror) [S1, unofficial].
    *   Flatten the processed pixels into the contiguous `AngleImage` structure for each rotation angle [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from source [S1, unofficial]
W_PIXELS = 64
H_PIXELS = 40
MIRROR_OFFSET = math.sqrt(2)  # Code uses SQRT_2; notes specify 1.0 [S1, unofficial]
SCREEN_OFFSET = 0.05          # Code uses 0.05; notes specify 0.25 [S1, unofficial]
SCREEN_Z_OFFSET = -1.0 + SCREEN_OFFSET
SCREEN_Y_OFFSET = -1.0 + SCREEN_OFFSET
NUM_SCREENS = 3
TOTAL_ANGLES = W_PIXELS * 8
ROWS_PER_ANGLE = 192          # From layout note [S1, unofficial]

def generate_pyramid_surface():
    """Generates the virtual mirror surface geometry [S1, unofficial]."""
    surface = []
    r = W_PIXELS / 2
    for x in range(W_PIXELS):
        for y in range(W_PIXELS):
            h = abs(x - r) + abs(y - r)
            if h >= H_PIXELS:
                continue
            z = H_PIXELS - 1 - h
            if x >= r and y >= r:
                color = (128, 128, 128)  # Gray
            elif x < r and y >= r:
                color = (255, 0, 0)    # Red
            elif x < r and y < r:
                color = (0, 255, 0)    # Green
            else:                      # x >= r and y < r
                color = (255, 0, 255)  # Magenta
            surface.append((x, y, z, color))
    return surface

def mirror_matrix(angle_rad, offset):
    """Computes the 4x4 homogeneous mirror reflection matrix [S1, unofficial]."""
    s = math.sin(angle_rad)
    c = math.cos(angle_rad)
    sin2 = s * s
    cos2 = c * c
    sin_cos = s * c
    # Source code uses negated s and c for coordinate alignment [S1, unofficial]
    return [
        [sin2 - cos2, -2 * sin_cos, 0, 0],
        [-2 * sin_cos, cos2 - sin2, 0, 0],
        [0, 0, 1, 0],
        [2 * offset * c, 2 * offset * s, 0, 1]
    ]

def encode_volumetric_data(voxels, angles):
    """Encodes 3D voxels into 2D screen frames per rotation angle [S1, unofficial]."""
    frames = []
    for angle in angles:
        # Initialize pixel buffer for this angle
        pixel_buffer = {}
        for (x, y, z, color) in voxels:
            # 1. Apply 2D rotation to (x, y)
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            x_rot = x * cos_a - y * sin_a
            y_rot = x * sin_a + y * cos_a

            # 2. Apply fixed 45-degree rotation to (y, z)
            inv_sqrt2 = 1.0 / math.sqrt(2)
            y_rot_new = y_rot * inv_sqrt2 - z * inv_sqrt2
            z_rot_new = y_rot * inv_sqrt2 + z * inv_sqrt2

            # 3. Apply mirror matrix
            M = mirror_matrix(angle, MIRROR_OFFSET)
            p_h = [x_rot, y_rot_new, z_rot_new, 1.0]
            res_x = sum(M[0][i] * p_h[i] for i in range(4))
            res_y = sum(M[1][i] * p_h[i] for i in range(4))
            res_z = sum(M[2][i] * p_h[i] for i in range(4))

            # 4. Project to screen coordinates
            screen_idx = 0  # Screen selection logic not detailed in source [G]
            pixel_x = int(res_x * W_PIXELS)
            pixel_y = int(res_y * H_PIXELS)

            # 5. Depth sorting and alpha zeroing pitfall
            addr = int(res_z)
            # Pitfall: If alpha channel is zero, force z-depth to 0 [S1, unofficial]
            if color[3] == 0:
                addr = 0

            key = (screen_idx, pixel_y, pixel_x)
            if key in pixel_buffer:
                existing_addr = pixel_buffer[key][3]
                if addr < existing_addr:  # Keep smaller addr (closest depth)
                    pixel_buffer[key] = (color[0], color[1], color[2], addr)
            else:
                pixel_buffer[key] = (color[0], color[1], color[2], addr)

        # Construct AngleImage structure [S1, unofficial]
        frame_data = [angle]
        # Initialize contiguous buffer: 4 bytes angle + 192 rows * 4 bytes RGBH
        frame_data.extend([0] * (ROWS_PER_ANGLE * 4))
        # Map pixel_buffer to the 192-row layout (exact mapping not specified in source) [G]
        for (s_idx, row, col), (r, g, b, h) in pixel_buffer.items():
            if 0 <= row < ROWS_PER_ANGLE:
                idx = (row * 4) + 1
                frame_data[idx] = r
                frame_data[idx+1] = g
                frame_data[idx+2] = b
                frame_data[idx+3] = h
        frames.append(frame_data)
    return frames
```
## Subtopics

### [Helical Display Surface Geometry & Balancing](8512-helical-display-surface-geometry-balancing.md)
Defines the mechanical geometry and dynamic balancing strategy for a rotating double-helix reflector. It minimizes aerodynamic drag and vibration while enabling "walk-around" viewing. Choose this when high-speed stability is required for laser-based VRDM variants.

## Operating characteristics
**Time Complexity:** $O(N \cdot A)$, where $N$ is the number of voxels and $A$ is the number of angles (frames) [S1, unofficial]. Each voxel is transformed and projected once per angle [S1, unofficial].
**Memory Complexity:** $O(S \cdot H \cdot W)$ for the screen buffer, where $S$ is the number of screens, $H$ is height, $W$ is width [S1, unofficial]. The `AngleImage` structure is fixed at 772 bytes per frame [S1, unofficial].
**Performance:** The method avoids per-pixel ray tracing, offering significant speedup over volumetric ray marching [S1, unofficial]. Performance is limited by the number of angles (`TOTAL_ANGLES`) and the resolution of the LED screens [S1, unofficial].
**Strengths:** Real-time capable for low-resolution volumes; simple optical setup; analytical projection avoids iterative solvers [S1, unofficial].
## Background
Originated from hackaday projects by hikaricai, VRDM is an early-stage volumetric display concept using rotating mirrors and surrounding LED screens [S1, unofficial]. It has evolved through multiple hardware versions (v1.0 with two spinning mirrors, v2.0 with one mirror and three screens, v3.0) [S1, unofficial]. The simulation pipeline was developed to encode volumetric data for these physical displays [S1, unofficial].
## Sources
[S1] hikaricai/vdrm, https://github.com/hikaricai/vdrm, fetched 2026-10-26 (unofficial)
