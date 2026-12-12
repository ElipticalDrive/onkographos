# Laser-based 3-D Volumetric Display (Rotating Helix with AO Scanner)

Also called: TI Omniview, Omniview, Helical Display System, AO-Scanned Helix Display, Double Helix Laser Display, Garcia and Williams method, Helical Volumetric Display, Rotating Helix Volumetric Display, Helix-based 3-D Volumetric Display, Rotating Helical Volumetric Display, Laser-Scanning Rotating Helix 3D Display, Volumetric Display using Helical Surface, Scanning Laser Helix 3D Volumetric Display, NRaD Scanning Laser Helix 3D Volumetric Display, Laser-based rotating double helix volumetric display

## Overview
A hardware-based volumetric display technique that projects 3-D image points (voxels) onto the surface of a rapidly rotating helical structure using computer-directed laser beams, creating a true 3-D image space visible to multiple viewers without eyewear [S1, S2, S4, unofficial]. Unlike planar displays that rely on psychological depth cues, this method forms physical voxels in all three spatial dimensions, providing physiological depth cues including motion parallax, accommodation, convergence, and binocular disparity [S2, S4, unofficial]. It sets itself apart from sibling methods like the basic Rotating Mirror Display by using a helical surface geometry to map the temporal domain (rotation angle) to the spatial Z-axis, allowing for random-access voxel addressing via Acousto-Optic (AO) scanners rather than raster scanning [S3, S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3-D Cartesian coordinates $(x, y, z)$ for each desired voxel, or a 2-D image buffer mapped to the helix geometry [S5, S2, unofficial].
*   **Output:** A 3-D volumetric image composed of discrete, illuminated voxels visible from all angles [S4, unofficial].

**Data Structures:**
The system uses a Dual-Port RAM to store image data [S3, unofficial].
*   **First Generation:** Holds 2-D points; exact bit layout not specified, but stores data on individual points [S3, unofficial].
*   **Second Generation:** Expanded to a minimum of 35,000 32-bit words [S3, unofficial]. Each word contains:
    *   12 bits for X coordinate.
    *   12 bits for Y coordinate.
    *   8 bits for intensity (brightness).
    *   Target expansion: 65,536 36-bit words (2 pages of 32K words for animation) [S3, unofficial].
*   **Addressing:** Points are sequentially read from Port B of the memory, starting with the address held in Counter B. Equal time slices are allotted for each voxel [S3, unofficial].

**Numbered Steps:**
1.  **Coordinate Mapping:** Translate raw 3-D coordinates $(x, y, z)$ into the memory layout. The Z-axis is mapped from the spatial domain to a temporal domain, where height maps to a specific memory location or time slot [S2, unofficial].
2.  **Synchronization:** Wait for a synchronization pulse from a sensor on the helix hub. Two magnetic sensors generate pulses at 0 and 180 degrees to initialize memory readout [S3, unofficial]. Counter B is reloaded with a beginning value from an Initial Register whenever the shaft reaches these angles [S3, unofficial].
3.  **Data Readout:** Read X-Y coordinate pairs from the Dual-Port RAM at the refresh rate. The Data B readout rate is controlled by a programmable timer (e.g., 82C54-2), programmed to increment the address every 12.0 microseconds [S3, unofficial].
4.  **Beam Deflection:** Send the X-Y coordinates to the AO scanner. The AO deflectors steer the laser beam to the calculated radial position on the helix surface [S2, S3, unofficial].
5.  **Illumination:** The laser beam illuminates the corresponding discrete point on the rotating helix surface. The intersection of the beam and the moving surface forms the voxel [S3, unofficial].
6.  **Persistence:** Repeat at the refresh rate (typically 20 Hz) to maintain persistence of vision [S1, unofficial].

**Formulas:**
*   **Refresh Rate vs. Rotation Speed:** For a double helix (2 blades) to achieve a specific refresh rate $R$:
    $$ \text{Rotation Rate (rpm)} = R \times 60 \times \text{No. of Blades} $$
    For $R = 20 \text{ Hz}$ and 2 blades, Rotation Rate $= 600 \text{ rpm}$ [S1, unofficial].
*   **Z-Position:** The vertical position $z$ as a function of rotation angle $\theta$ (radians) and helix height $h$:
    $$ z = \frac{h \cdot \theta}{2\pi} $$
    (Assuming a linear pitch) [S1, unofficial].
*   **Vertical Velocity:** The speed of a point on the helix surface in the Z-direction:
    $$ v_z = \frac{dz}{dt} = \frac{dz}{d\theta} \frac{d\theta}{dt} = \frac{h}{2\pi} \cdot 2\pi f = h \cdot f $$
    Where $f$ is the rotation frequency in rev/sec [S1, unofficial].
*   **Voxel Rate:**
    $$ \text{Voxel Rate} = \frac{1}{\text{Access Time}} $$
    For 10 $\mu$sec access, max voxel rate is 100,000 voxels/sec [S1, unofficial].
*   **Usable Voxels per Frame:**
    $$ \text{Usable Voxels} = \frac{\text{Voxel Rate}}{\text{Refresh Rate}} - \text{Dwell Time Voxels} $$
    For 100,000 voxels/sec and 20 Hz refresh, theoretical max is 5,000 voxels [S1, unofficial].
*   **AO Deflection Angle:**
    $$ \Delta \theta = \frac{\lambda \Delta f}{v_a} $$
    Where $\lambda$ is optical wavelength, $\Delta f$ is frequency bandwidth, and $v_a$ is acoustic velocity [S3, unofficial].
*   **Bragg Angle:**
    $$ 2\alpha = \frac{f \lambda}{v} $$
    Derived from $\lambda = v/f$ and $2 \sin \alpha = \lambda / \Lambda$, assuming small angles [S3, unofficial].
*   **Resolvable Spots:**
    $$ N = \frac{\Delta(2\alpha)}{\alpha_{\min}} = \Delta f \cdot \tau $$
    Where $\tau$ is acoustic transit time and $\alpha_{\min} = \lambda/D$ is the diffraction spread [S3, unofficial].
*   **Beam Divergence:**
    $$ \theta = \frac{\lambda}{d} $$
    Where $\theta$ is initial beam divergence angle and $d$ is laser beam waist diameter [S1, unofficial].
*   **Z-Determination:**
    $$ z = f(x, y, \theta) $$
    Any planar position $(x, y)$ combined with rotation angle $\theta$ determines the vertical voxel position $z$ [S1, unofficial].

**Parameters:**
*   **Helix Dimensions:** 36 inches diameter, 18 inches height (Laboratory/Second Gen); 12 inches diameter, 8 inches height (Transportable/Compact) [S1, S2, S4, unofficial].
*   **Rotation Speed:** 600 rpm (Double Helix, 20 Hz refresh); 1200 rpm (Single Helix, 20 Hz refresh) [S1, S4, unofficial].
*   **Refresh Rate:** 20 Hz [S3, S4, unofficial].
*   **Voxel Size:** 2.5 mm (Standard); 1.5 mm (24-inch system); 0.7 mm (Compact 12-inch system) [S1, S4, unofficial].
*   **Voxel Capacity:** 40,000 voxels per color per frame (Second Gen); 160,000 total voxels (Transportable 2-color) [S1, S2, unofficial].
*   **Laser Sources:** 647 nm (Red), 515 nm (Green); or 532 nm (Green, Nd:YAG), 633 nm (Red, HeNe) [S1, S3, unofficial].
*   **AO Scanner:** TeO2 deflectors, 440 MHz modulator, 75-125 MHz sweep range [S1, unofficial].
*   **Brightness:** 256 levels per color [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(voxel_list, helix_height_mm, rotation_rpm, refresh_hz, access_time_us):
    # Calculate parameters
    voxel_rate = 1_000_000 / access_time_us  # voxels per second
    max_voxels_per_frame = voxel_rate / refresh_hz
    dwell_time_us = access_time_us  # Minimum dwell equals access time
    
    # Memory Setup: Dual-port RAM (35,000 words, 32-bit each)
    # Format: [12-bit X, 12-bit Y, 8-bit Intensity]
    memory = [0] * 35000
    
    # Map 3D coordinates to memory addresses
    # Z maps to time/memory slot based on rotation speed
    for (x, y, z, intensity) in voxel_list:
        # Calculate memory address based on Z-height and rotation timing
        address = int((z / helix_height_mm) * max_voxels_per_frame) % len(memory)
        # Pack X, Y, Intensity into 32-bit word
        word = (x << 20) | (y << 8) | intensity
        memory[address] = word

    # Synchronization Sensors (simulated hardware triggers)
    # Magnetic sensors at 0 and 180 degrees reload Counter B
    counter_b = 0
    initial_register_value = 0
    
    # AO Scanner Configuration
    # Deflectors: X, Y. Modulator: TeO2. Sweep: 75-125 MHz. Beam diameter: 3.0 mm
    # Resolution: 4095 steps per axis
    def set_deflection(x, y):
        freq_x = 75e6 + (x / 4095.0) * 50e6
        freq_y = 75e6 + (y / 4095.0) * 50e6
        # Hardware applies RF frequencies to deflectors
    def set_intensity(intensity):
        # Hardware sets RF power to AO modulator
    def emit_pulse(duration_us):
        # Hardware triggers laser pulse for duration

    # Main Loop synchronized with Helix Rotation
    while True:
        # Wait for synchronization pulse (0 or 180 degrees)
        # In practice, hardware interrupts trigger this
        if sensor_0_deg or sensor_180_deg:
            # Reload Counter B with initial value
            counter_b = initial_register_value
            
            # Readout rate controlled by timer (e.g., 12.0 us increment)
            for i in range(max_voxels_per_frame):
                # Read X, Y, Intensity from memory
                word = memory[counter_b]
                x = (word >> 20) & 0xFFF
                y = (word >> 8) & 0xFFF
                intensity = word & 0xFF
                
                # Direct Laser Beam
                set_deflection(x, y)
                
                # Modulate Laser Intensity
                set_intensity(intensity)
                emit_pulse(dwell_time_us)
                
                # Increment Counter
                counter_b += 1
                
                # Check for next synchronization pulse if needed
                if sensor_0_deg or sensor_180_deg:
                    break
```

**Edge Cases and Pitfalls:**
*   **Polarization Mismatch:** The first-order beam from the deflector has its polarization rotated 90 degrees. If the input beam is vertically polarized, the Y-deflector must precede the X-deflector to ensure horizontal polarization enters the X-deflector, avoiding the need for waveplates [S1, unofficial].
*   **Beam Shape:** The beam from the modulator is not circular (approx 3 mm x 6 mm). The 6-mm dimension causes diffraction lobes and excessive access time. Apertures must be installed to produce a 3-mm circular beam, discarding optical power [S1, unofficial].
*   **Occlusion Zones:** Reflective helix blades can block displayed image portions. Mitigated by using a translucent helix and projecting lasers from below [S1, unofficial].
*   **Center Shaft Dead Zone:** The steep helical slope near the central axis causes elongation and distortion of the laser spot, making it unusable for image generation; handled by restricting primary image creation to regions midway between the center and the rim [S1, unofficial]. The center shaft also creates a dead zone where voxels cannot be placed [S1, unofficial].
*   **Flicker:** Low update rates (10-20 Hz) can cause flicker perception. The 20 Hz refresh rate is a compromise between voxel count and flicker [S4, unofficial].

## Subtopics

### [Phase-Controlled Laser Pointing for Swept Displays](10333-phase-controlled-laser-pointing-for-swept-displays.md)
Phase-controlled laser pointing is an interaction method for swept volumetric displays that resolves the ambiguity of laser pointers projecting continuous lines across the volume. By synchronizing the laser pulse frequency with the display's sweep frequency and adjusting the phase offset via an analog joystick, the user can position a discrete laser dot at a specific height (z-coordinate) on the helical display surface. This method serves as an alternative to distance-controlled depth pointing, offering precise manual control over the selection ray's position rather than relying on physical proximity.

### [Spot Size Reduction Methods](11725-spot-size-reduction-methods.md)
This method defines four optical and mechanical strategies to reduce the laser spot diameter and the corresponding addressable area on a rotating helical volumetric display. The original system produced a 4 mm spot diameter, which these methods aim to reduce to approximately 1.7–2.0 mm.

## Operating characteristics
*   **Time Complexity:** The system is limited by the access time of the AO scanner. Single-channel access time is 10 $\mu$sec, limiting voxel rate to 100,000 voxels/sec. Four-channel systems reduce access time to 5 $\mu$sec, achieving 800,000 voxels/sec [S1, S3, unofficial].
*   **Memory Complexity:** Requires Dual-Port RAM. First generation held 2-D points; Second generation uses 35,000-65,536 32/36-bit words [S3, unofficial].
*   **Measured Performance:**
    *   **Laboratory Model (36-inch):** 40,000 voxels per color per frame at 20 Hz (120,000 total). Voxel size 2.5 mm. Refresh rate 20 Hz. Rotation 600 rpm [S1, S2, S4, unofficial].
    *   **Transportable Model (12-inch):** 80,000 voxels per color per frame (160,000 total). Voxel size 0.7 mm. Refresh rate 20 Hz. Rotation 1200 rpm (single helix) [S1, unofficial].
    *   **Throughput:** Up to 3.2 million voxels/sec total (1.6 million per area) [S1, unofficial].
*   **Scaling:** Voxel count scales with the number of parallel AO scanner channels. Increasing resolution via multiple channels is hampered by high cost and bulky hardware [S1, S5, unofficial].
*   **Strengths:** Provides true 3-D volumetric images with physiological depth cues (parallax, accommodation). Viewable by multiple users from all angles without eyewear. Random access allows for dynamic, non-raster images [S2, S4, unofficial].
*   **Limitations:** Limited voxel count compared to raster displays. Voxel size limits fine detail. Occlusion zones (mitigated by translucent helix). Flicker at 20 Hz. High cost and bulk of AO scanners [S1, S4, S5, unofficial].
*   **When to Use:** Applications requiring true 3-D visualization for group viewing, such as air traffic control, submarine navigation, battle management, and medical imaging [S1, S2, S3, unofficial].
*   **When Not to Use:** Applications requiring high-resolution fine lines, small details, or interposition/occlusion depth cues (voxels are transparent) [S4, unofficial].

## Background
*   **Origin:** The concept was invented by Professor Rüdiger Hartwig at the University of Stuttgart in the early 1980s [S1, S2, S3, unofficial].
*   **Development:** Feasibility was demonstrated by Dr. R. D. Williams and his team at Texas Instruments in late 1989 [S1, unofficial]. R&D continued at SSC San Diego (Naval Command, Control, and Ocean Surveillance Center) starting in early 1990, funded by Navy/Air Force/DARPA [S1, S3, unofficial].
*   **Generations:**
    *   **First Generation:** Used a horizontal spin axis, opaque aluminum construction, and required same-side illumination/viewing. Limited to ~4,000 voxels per color [S1, S3, unofficial].
    *   **Second Generation:** Used a vertical spin axis, translucent polystyrene helix, and overhead projection. Improved to 40,000 voxels per color. Developed by NEOS Technologies [S1, S2, S3, unofficial].
    *   **Transportable/Commercial:** Compact 12-inch system with solid-state lasers and translucent helix. Commercialized via CRADA with NEOS Technologies and RGB Technology in 1995 [S1, unofficial].
*   **Usage:** Deployed on USS Stennis (JWID 97), SSC San Diego Command Center of the Future. Used for military (ATC, ASW), medical, and commercial applications [S1, S2, S3, S5, unofficial].

## Sources
[S1] DTIC ADA358303: Improved Second-Generation 3-D Volumetric Display System. Revision 2, https://archive.org/details/DTIC_ADA358303, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA306215: Laser-Based 3-D Volumetric Display System (The Improved Second Generation)., https://archive.org/details/DTIC_ADA306215, fetched 2026-10-26 (unofficial)
[S3] DTIC ADA264825: Laser Based 3D Volumetric Display System, https://archive.org/details/DTIC_ADA264825, fetched 2026-10-26 (unofficial)
[S4] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
[S5] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
