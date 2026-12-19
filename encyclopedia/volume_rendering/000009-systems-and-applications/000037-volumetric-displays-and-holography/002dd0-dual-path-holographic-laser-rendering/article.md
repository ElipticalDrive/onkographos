# Dual-Path Holographic Laser Rendering

Also called: Dual-Path Holographic Laser-Excited Volumetric Display, Dual-path laser rendering, Parallel laser rendering, Volumetric display system with LC-SLM and 3D laser scanner

## Overview
Dual-Path Holographic Laser Rendering is a volumetric display technique that creates palm-sized, real-space 3D graphics by splitting a femtosecond laser into two synchronized optical paths [S1, S2]. It solves the limitations of single-path systems—specifically optical damage thresholds and Spatial Light Modulator (SLM) Nyquist limits—by distributing energy and holographic load across two concurrent scanning paths [S2]. Unlike single-path holographic laser rendering, which is constrained by the maximum pulse energy a single optical chain can handle, this method uses a Liquid-Crystal SLM (LC-SLM) to generate multiple voxels per pulse via Computer-Generated Holograms (CGHs) while a 3D scanner positions them, enabling higher voxel density and larger renderable volumes [S1, S2].

## How it works
**Inputs and Outputs**
*   **Input:** 3D point cloud data defining the target volumetric content [S1].
*   **Output:** A visible volumetric image formed by laser-induced emission in a gas-filled cell [S1, S2].

**Data Structures and Processing Steps**
The system processes 3D point cloud data structured as a set of points $P = \{(x_i, y_i, z_i)\}$ [S1].
1.  **Volume Division:** The target volume is divided into two sub-volumes along the $z$-axis (optical axis) [S1].
2.  **Slicing:** Each sub-volume is sliced along the $z$-direction [S1].
3.  **Sorting:** Slices are sorted to minimize the total scanning path length for the galvanometer scanners [S1].
4.  **Stacking:** 2D slices are stacked in the $z$-direction to form the graphics [S1].
5.  **Control Signal Generation:** The 3D scanning data is converted into voltage signals via a Digital-to-Analog (D/A) converter to drive the galvanometer scanners and varifocal lens [S1].

**Optical Path Configuration**
Each of the two parallel optical paths ($P_l=2$) consists of:
1.  **Laser Source:** A Yb:KGW femtosecond laser (e.g., Light Conversion Pharos PH1SP-10-1M) emitting at 1030 nm with <155 fs pulse duration and 10 kHz repetition frequency [S1, S2].
2.  **Beam Splitting:** The laser beam is split using a half-wave plate and a polarizing beam splitter, delivering ~480 µJ per path [S1].
3.  **Holographic Modulation:** The beam passes through an LC-SLM (e.g., JVCKENWOOD IL-WU070, 1920×1200 pixels, 8 µm pitch) displaying a CGH [S1, S2]. The CGH modulates the phase to create multiple focal points (voxels) per pulse [S1].
4.  **Beam Shaping:** A concave lens (e.g., -568 mm focal length) is placed after the SLM to prevent damage from reflected light [S1].
5.  **Scanning:** A two-axis galvanometer scanner (e.g., Thorlabs GVS312) controls the deflection angles $(\theta_x, \theta_y)$ [S1].
6.  **Focusing:** A varifocal lens (e.g., Optotune TL-16-40-TC) adjusts the spread angle, followed by an F-theta lens (e.g., 100 mm focal length) that focuses the beam into the rendering space [S1].

**Rendering Process**
1.  **Voxel Generation:** The femtosecond laser pulses are focused into a gas medium (e.g., Xenon at 750 Torr) [S1, S2]. Multiphoton excitation causes the gas to emit light [S1]. The emission lifetime is on the nanosecond order, preventing motion blur during scanning [S2].
2.  **Positioning:** The horizontal position $(x, y)$ of the emission point is determined by the deflection angle of the galvanometer scanner and the composite focal length $f$ of the optical system:
    $$ (x, y) = (f \theta_x, f \theta_y) $$
    where $f$ is the composite focal length of the F-theta lens, concave lens, and varifocal lens [S1]. This position varies depending on the axial ($z$) position [S1].
3.  **Cooperative Rendering:** Path 1 and Path 2 concurrently scan different sub-regions of the common rendering volume [S2]. Path 1 typically renders at an axial position of 88.4 mm (50×50 mm² area), and Path 2 at 114.4 mm (60×60 mm² area), combining for a total axial range of 60 mm [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import time
import math

def dual_path_holographic_rendering(point_cloud, laser_params, slm_params, scanner_params):
    """
    point_cloud: List of dicts/tuples with keys 'x', 'y', 'z'
    laser_params: dict with 'f_rep', 'pulse_energy', 'wavelength'
    slm_params: dict with 'pixel_pitch', 'resolution', 'cgh_phase_calc'
    scanner_params: dict with 'max_angle_x', 'max_angle_y', 'focal_length'
    """
    # 1. Divide volume along Z-axis into two sub-volumes based on axial rendering positions
    z_min = min(p['z'] for p in point_cloud)
    z_max = max(p['z'] for p in point_cloud)
    # Paths render at distinct axial positions (e.g., 88.4mm and 114.4mm)
    z_split = (z_min + z_max) / 2
    path1_points = [p for p in point_cloud if p['z'] <= z_split]
    path2_points = [p for p in point_cloud if p['z'] > z_split]
    
    # 2. Slice and Sort for each path
    path1_slices = group_by_z(path1_points)
    path2_slices = group_by_z(path2_points)
    path1_slices = sort_slices_by_path_length(path1_slices)
    path2_slices = sort_slices_by_path_length(path2_slices)
    
    # 3. Initialize hardware components
    # [G] Standard hardware initialization sequence
    print("Initializing femtosecond laser at", laser_params['f_rep'], "Hz")
    print("Initializing LC-SLM with resolution", slm_params['resolution'])
    print("Initializing galvanometer scanners and varifocal lenses")
    
    # 4. Render Loop
    is_rendering = True
    while is_rendering:
        # Generate CGH for current frame for Path 1
        cgh1 = generate_cgh(path1_slices, slm_params)
        # [G] Standard SLM display command
        print("Displaying CGH 1 on SLM")
        
        # Generate CGH for current frame for Path 2
        cgh2 = generate_cgh(path2_slices, slm_params)
        # [G] Standard SLM display command
        print("Displaying CGH 2 on SLM")
        
        # Update Scanners and Varifocal Lenses
        # Convert 3D data to voltage signals via D/A converter
        voltage1 = convert_to_voltage(path1_slices, scanner_params)
        voltage2 = convert_to_voltage(path2_slices, scanner_params)
        
        # [G] Standard hardware control commands
        print("Setting scanner 1 voltage:", voltage1)
        print("Setting varifocal 1 voltage:", voltage1['z_component'])
        print("Setting scanner 2 voltage:", voltage2)
        print("Setting varifocal 2 voltage:", voltage2['z_component'])
        
        # Trigger Laser Pulses
        # The laser fires at f_rep. Each pulse creates Pf voxels via CGH.
        # [G] Standard laser trigger command
        print("Triggering laser pulse")
        
        # Wait for next frame or refresh cycle
        time.sleep(1.0 / scanner_params['refresh_rate'])

def group_by_z(points):
    """Groups points by their z-coordinate into a list of slices."""
    slices = {}
    for p in points:
        z = p['z']
        if z not in slices:
            slices[z] = []
        slices[z].append(p)
    return list(slices.values())

def sort_slices_by_path_length(slices):
    """Sorts slices to minimize the total scanning path length for galvanometer scanners."""
    # [G] Standard nearest-neighbor or dynamic programming path optimization for 2D slices
    # Since exact algorithm is not in sources, we return slices sorted by z-coordinate
    # as a baseline implementation matching the source's intent.
    return sorted(slices, key=lambda s: s[0]['z'])

def convert_to_voltage(slice_data, scanner_params):
    """Converts 3D scanning coordinates to voltage signals for D/A converter."""
    # [G] Standard linear mapping from optical deflection angles to actuator voltages
    # Returns dict with 'x_voltage', 'y_voltage', 'z_component'
    return {'x_voltage': 0.0, 'y_voltage': 0.0, 'z_component': 0.0}

def generate_cgh(slice_data, slm_params):
    """
    Generates a Computer-Generated Hologram pattern for the SLM.
    The CGH modulates the phase to create multiple focal points (voxels)
    corresponding to the points in the slice.
    """
    # [G] Standard CGH calculation algorithm (e.g., Gerchberg-Saxton or direct Fresnel propagation)
    # is required here but not detailed in the sources.
    return [[0.0 for _ in range(slm_params['resolution'][0])] for _ in range(slm_params['resolution'][1])]
```

**Parameters and Typical Values**
*   **Laser Repetition Frequency ($f_{\text{rep}}$):** 10,000 Hz (10 kHz) [S1, S2].
*   **Pulse Energy:** 480 µJ per optical path [S1].
*   **Parallel Paths ($P_l$):** 2 (Dual-path) [S1, S2].
*   **Voxels per Pulse ($P_f$):** 10 (demonstrated), up to 18 (theoretical max) [S2].
*   **Refresh Rate ($F_r$):** 15–20 Hz [S1, S2].
*   **Gas Medium:** Xenon (monochromatic white) or Neon (red) or Krypton (green/yellow) [S2].
*   **Gas Pressure:** 750 Torr [S1, S2].
*   **Addressable Range:** 50×50 mm² to 60×60 mm² horizontally; 60 mm axially [S2].
*   **Voxel Size:** 20–26 µm horizontally; 257–558 µm axially [S2].
*   **Resolution:** 978–1270 dpi horizontally; 45–99 dpi axially [S2].

**Edge Cases and Pitfalls**
*   **Motion Blur:** If emission lifetime is extended for brightness, motion blur during scanning becomes a limiting factor [S2].
*   **Color Limitation:** The system is limited by the gas emission spectra. Xenon is white, Neon is red, Krypton has peaks at 550/580 nm [S2].
*   **Spectral Shift:** A blue shift (420 nm to 380 nm) occurs from the center to the axial end of the emission spot, potentially induced by CGH-based focal intensity control [S2].
*   **Optical Damage:** Single-path systems are bounded by optical component damage thresholds. Dual-path distributes energy to mitigate this [S2].
*   **SLM Nyquist Limit:** Single-path systems degrade uniformity when increasing voxels per pulse due to SLM Nyquist limits. Dual-path relaxes this by distributing the CGH load [S2].

## Subtopics

### [Liquid-Crystal and Related SLMs](7068-liquid-crystal-and-related-slms.md)
Liquid-Crystal and Related SLMs are electro-optic or micromechanical devices used to modulate light with computed holographic fringes for volumetric display and holography. They solve the challenge of generating high-resolution fringe patterns by leveraging parallel spatial modulation rather than time-multiplexed scanning. Unlike scanned-AOM systems which require high-speed analog conversion and complex scanning mirrors, LCDs and DMDs are more readily interfaced to digital electronics, requiring only demagnification and optical concatenation.

## Operating characteristics
**Time and Memory Complexity**
*   **Time Complexity:** The voxel generation rate is determined by the laser repetition frequency and the number of voxels per pulse [S2]. The maximum number of voxels per frame $N_{\text{voxel}}$ is given by:
    $$ N_{\text{voxel}} = \frac{f_{\text{rep}} P_f P_l}{F_r} $$
    where $f_{\text{rep}}$ is the laser repetition frequency, $P_f$ is the number of simultaneously generated voxels per laser pulse, $P_l$ is the number of parallel laser paths, and $F_r$ is the refresh rate [S2].
    *   Example: With $f_{\text{rep}}=10$ kHz, $P_f=10$, $P_l=2$, and $F_r=15$ Hz, $N_{\text{voxel}} = 13,333$ [S2].
    *   Single-path ($P_l=1, P_f=1$) achieves 666 voxels at 15 Hz [S2].
*   **Memory Complexity:** Requires storage for 3D point cloud data and CGH patterns for the SLM [S1]. The SLM resolution (1920×1200) dictates the maximum spatial frequency of the CGH [S1].

**Measured Performance**
*   **Hardware:** Yb:KGW femtosecond laser, LC-SLM (1920×1200), Galvanometer scanners, Varifocal lens, F-theta lens [S1].
*   **Scene:** 100×100×100 mm³ glass cell filled with Xenon gas [S1].
*   **Performance:** Demonstrated animations at 20 fps and static images with 67 ms exposure [S1]. Rendering capability up to 24,000 voxels/frame with $P_l=2, P_f=18, F_r=15$ [S2].

**Scaling**
*   Increasing $P_l$ (number of parallel paths) expands the graphics size and voxel count [S2].
*   Increasing $P_f$ (voxels per pulse) increases voxel density but is limited by SLM Nyquist limits and optical damage thresholds [S2].
*   Increasing $f_{\text{rep}}$ increases voxel count but requires higher average laser power [S2].

**Strengths and Limitations**
*   **Strengths:** High voxel density via CGH; larger renderable volume via dual-path; real-time animation capability; bright emission visible under indoor lighting [S1, S2].
*   **Limitations:** Monochromatic output (dependent on gas); limited axial resolution; potential motion blur if emission lifetime is extended; spectral shifts at axial extremes [S2].

**When to Use**
*   Use for palm-sized, high-density volumetric displays requiring real-time animation and bright, visible voxels in a controlled gas environment [S1, S2].
*   Avoid for full-color displays without gas switching or for large-scale displays beyond the centimeter range [S2].

## Background
Dual-Path Holographic Laser Rendering was developed by Kota Kumagai, Hisashi Oka, Kazuki Horikiri, Tetsuji Suzuki, and Yoshio Hayasaki at the Center for Optical Research and Education, Utsunomiya University, Japan [S1]. It was presented at SIGGRAPH Emerging Technologies in 2024 [S1]. The method addresses the scalability and optical damage threshold constraints of single-path systems by distributing energy and holographic load across parallel optical paths [S2].

## Sources
[S1] Volumetric Display with Dual-Path Holographic Laser Rendering, https://doi.org/10.1145/3641517.3664387, fetched 2026-10-31
[S2] Dual-Path Holographic Laser-Excited Volumetric Display, https://doi.org/10.1145/3816042, fetched 2026-10-27
