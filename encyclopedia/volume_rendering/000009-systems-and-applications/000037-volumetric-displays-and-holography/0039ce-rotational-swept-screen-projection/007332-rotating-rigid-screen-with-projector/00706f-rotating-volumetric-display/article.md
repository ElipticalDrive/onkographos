# Rotating Volumetric Display

Also called: Helical Screen Volumetric Sweep, Helical slicing display

## Overview
A Rotating Volumetric Display is a physical 3D display system that uses a rotating helical screen and synchronized projectors to sweep volumetric images into space [S1, unofficial][S2]. It addresses the frame-rate limitations of reciprocating linear displays by enabling higher rotation speeds, though it introduces greater mechanical and optical complexity [S1, unofficial]. It is distinguished from sibling methods by its continuous helical surface, which requires a dedicated helical slicing algorithm for content generation [S1, unofficial].

## How it works
The system builds on the shared principles of rotating rigid screens [Rotating Rigid Screen with Projector](22705-rotating-rigid-screen-with-projector.md).

**Inputs and Outputs:**
*   **Input:** 3D volumetric data (voxel grid); rotation angle $\theta(t)$ from rotary encoder; projector frame buffers.
*   **Output:** Projected light pattern on the helical screen surface.

**Data Structures:**
*   **Helical Screen Geometry:** Defined by radius $R$, height $H$, and blade count $N_b$ [S2]. Prototype values: $R=120$ mm, $H=160$ mm, $N_b=3$ [S2].
*   **Kinematics:** Rotation speed $\omega=5$ rps, yielding sweep frequency $f_s = N_b \times \omega = 15$ Hz [S2].
*   **Control:** PID controller driving a DC motor, synchronized with a rotary encoder [S2].

**Algorithm: Helical Slicing**
1.  **Helical Slicing:** Process 3D data using a helical slicing algorithm instead of a linear slicing algorithm [S1, unofficial].
2.  **Projector Alignment:** Align three projectors (red, green, blue) into the same physical space [S1, unofficial].
3.  **Keystone Calibration:** Apply keystone calibration to align the RGB channels on the curved helical surface [S1, unofficial].
4.  **Synchronous Update:** Update the image buffer synchronously with the encoder feedback [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_rotating_volumetric(voxels, theta, encoder_position, projector_params):
    """
    Renders a frame for the rotating volumetric display.
    Args:
        voxels: 3D array of voxel colors/intensities.
        theta: Current rotation angle in radians.
        encoder_position: Precise angular position from rotary encoder.
        projector_params: Calibration data for RGB projectors (positions, intrinsic, homography).
    Returns:
        rgb_image: 2D image to project.
    """
    # Helix geometry parameters [S2]
    R = 120.0  # mm
    H = 160.0  # mm
    Nb = 3     # blade count

    # 1. Compute screen surface point at current rotation angle
    x_s = R * math.cos(theta)
    y_s = R * math.sin(theta)
    z_s = (H / (2 * math.pi)) * theta

    # 2. Initialize output image buffer
    height, width = projector_params['resolution']
    rgb_image = [[(0, 0, 0) for _ in range(width)] for _ in range(height)]

    # 3. Process each RGB projector channel
    for channel in ['red', 'green', 'blue']:
        p_pos = projector_params['positions'][channel]
        H_mat = projector_params['homography'][channel]

        # 4. Compute ray from projector to screen point
        ray_dir = (x_s - p_pos[0], y_s - p_pos[1], z_s - p_pos[2])
        mag = math.sqrt(ray_dir[0]**2 + ray_dir[1]**2 + ray_dir[2]**2)
        ray_dir = (ray_dir[0]/mag, ray_dir[1]/mag, ray_dir[2]/mag)

        # 5. Intersect ray with voxel grid (standard DDA ray marching)
        voxel_color = (0, 0, 0)
        t = 0.0
        step = 0.5  # mm step size
        while t < 200.0:  # max projection distance
            pt = (p_pos[0] + t*ray_dir[0], p_pos[1] + t*ray_dir[1], p_pos[2] + t*ray_dir[2])
            # Standard grid bounds check and lookup
            if 0 <= pt[0] < voxels.shape[0] and 0 <= pt[1] < voxels.shape[1] and 0 <= pt[2] < voxels.shape[2]:
                voxel_color = voxels[int(pt[0]), int(pt[1]), int(pt[2])]
                break
            t += step

        # 6. Map 3D screen point to 2D projector pixel coordinates via homography
        u = (H_mat[0][0]*x_s + H_mat[0][1]*y_s + H_mat[0][2]) / (H_mat[2][0]*x_s + H_mat[2][1]*y_s + H_mat[2][2])
        v = (H_mat[1][0]*x_s + H_mat[1][1]*y_s + H_mat[1][2]) / (H_mat[2][0]*x_s + H_mat[2][1]*y_s + H_mat[2][2])

        # 7. Write color to image buffer with keystone correction
        if 0 <= u < width and 0 <= v < height:
            rgb_image[int(v)][int(u)] = voxel_color

    return rgb_image
```

**Edge Cases and Pitfalls:**
*   **Dead Spot:** A vortex-like hole appears in the center of the image where the surface velocity is insufficient to maintain the persistence of vision illusion [S1, unofficial]. Content creation must account for this central void [S1, unofficial].
*   **Keystone Fringing:** Misalignment in the complex keystone calibration of the three projectors can result in color fringing (e.g., pink fringing around icons) [S1, unofficial].
*   **Precision:** Synchronization between the screen's angular position and the projected frame index is critical; misalignment causes Z-depth distortion [G].

## Operating characteristics
*   **Time Complexity:** Proportional to voxel grid resolution and number of projectors. Helical slicing requires per-frame coordinate transformation [G].
*   **Memory Complexity:** Stores 3D voxel data and per-projector calibration matrices (intrinsic, homography) [G].
*   **Performance:** Delivers higher frame rates than reciprocating displays [S1, unofficial]. Prototype sweep frequency: 15 Hz [S2].
*   **Scaling:** Harder to scale up than linear displays due to mechanical difficulty of moving large glass screens at high speeds for a solid illusion [S1, unofficial].
*   **Strengths:** Larger projection area possible; higher frame rates; illusion visible to standard cameras [S1, unofficial].
*   **Limitations:** Central dead spot; complex RGB alignment/calibration; mechanical complexity of helical screen and PID motor control [S1, unofficial][S2].

## Background
The Rotating Volumetric Display was developed by Voxon Photonics as an alternative to their linear "glass shaker" technology to achieve higher frame rates [S1, unofficial]. The screen resembles a drill bit with ramps and drop-offs, with projectors positioned above [S1, unofficial]. An academic implementation detailed a helical screen driven by a Maxon A-MAX32 DC motor and Autonics rotary encoder under PID control [S2].

## Sources
[S1] Voxon hologram volumetric display (2019), https://newatlas.com/vr/voxon-photonics-3d-hologram-volumetric-displays/, fetched 2026-10-26 (unofficial)
[S2] A Low-Latency Volumetric Display and Its Application to an ..., https://dl.acm.org/doi/full/10.1145/3756884.3765980, fetched 2026-10-29
