# Acousto-Optic Random Access Scanning with Parallel Channels

Also called: AO Laser Scanner, Four-Channel Parallel Processing Scanner

## Overview
Acousto-Optic Random Access Scanning with Parallel Channels is a volumetric display technique that uses multiple acousto-optic (AO) deflectors operating in parallel to address voxels in a display volume [S1, unofficial]. It solves the bottleneck of finite acoustic wave travel time ("access time") in single-channel scanners, which limits the number of addressable voxels per frame at a fixed refresh rate [S1, unofficial]. Unlike single-channel scanners, which suffer from intensity drop-off as voxel density increases due to reduced on-time, this method couples several scanners to distribute the workload and maintain image intensity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A single-mode laser beam (1.6 mm diameter) and high-speed position/intensity data transmitted via a custom computer interface card [S1, unofficial].
*   **Output:** A scanned light beam projecting voxels onto a helical display surface [S1, unofficial].

**Data Structures:**
*   **Control Data:** High-speed data packets sent to the scanner electronics independent of the host computer speed, managed by a 10-layered printed circuit control board [S1, unofficial].
*   **Frequency Sets:** Each AO deflector is loaded with specific acoustic frequencies corresponding to desired beam deflection angles [S1, unofficial].

**Optical Layout and Components:**
1.  **Light Source:** An argon ion gas laser (up to 1 W) provides the initial beam [S1, unofficial].
2.  **Beam Splitting:** The single input beam is split into four paths (Channels A, B, C, D) using beam splitters [S1, unofficial].
3.  **Modulation:** Each beam is focused into a 440 MHz Tellurium Dioxide (TeO$_2$) Acousto-Optic Modulator (AOM) [S1, unofficial].
4.  **Collimation:** Beams are recollimated to a diameter of 3 mm [S1, unofficial].
5.  **Deflection:** Beams are sent to x and y TeO$_2$ AO deflectors (50 MHz bandwidth) [S1, unofficial].
6.  **Combining:** Outputs from Channels A and B are combined using a half-wave plate and a polarizing beam splitter [S1, unofficial]. Channels C and D are combined identically [S1, unofficial].
7.  **Projection:** The two combined outputs are projected downward onto the helix using a final lens pair, which increases angular magnification by ~2.5x [S1, unofficial].

**Numbered Steps:**
1.  **Polarization Maintenance:** Maintain vertical polarization at the input beam to align parallel to the acoustic wave direction in the deflectors, avoiding corrective wave plates [S1, unofficial].
2.  **Beam Reduction:** Reduce the optical beam diameter in the AO deflectors from 6 mm to 3 mm [S1, unofficial].
3.  **Frequency Loading:** Load the x and y deflectors with desired frequencies [S1, unofficial]. The deflectors are swept from 75 to 125 MHz [S1, unofficial].
4.  **Blanking:** During the "access time" (fill time), blank the laser beam with a modulator to prevent image smearing caused by multiple frequencies being present in the beam deflection path [S1, unofficial].
5.  **On-Time Activation:** Turn on the modulator for the specified "on-time" after the acoustic wave has traveled across the laser beam to achieve 100% deflection [S1, unofficial].
6.  **Channel Combination:** Combine A/B and C/D outputs via half-wave plates and polarizing beam splitters to ensure all four channels can overlap anywhere in the helix volume [S1, unofficial].
7.  **Projection:** Project the combined beams onto the helix using the final lens pair [S1, unofficial].

**Formulas and Parameters:**
*   **Time-Bandwidth Product ($TB$):**
    $$ TB = \Delta f \times \Delta t $$
    Where $\Delta f$ is the deflector sweep range (125 MHz - 75 MHz = 50 MHz) and $\Delta t$ is the sweep time (5 $\mu$sec) [S1, unofficial].
    $$ TB = 50 \times 10^6 \text{ Hz} \times 5 \times 10^{-6} \text{ s} = 250 $$ [S1, unofficial].
*   **Access Time Reduction:** Reducing beam diameter from 6 mm to 3 mm lowers access time from 10 $\mu$sec to 5 $\mu$sec [S1, unofficial].
*   **Voxel Capacity:**
    *   Per Channel: Up to 10,000 voxels/frame [S1, unofficial].
    *   Total System: 4 channels $\times$ 10,000 voxels = 40,000 voxels per color [S1, unofficial].
*   **Refresh Rate:** 20 Hz [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parameters from S1
ACCESS_TIME_US = 5.0
SWEEP_TIME_US = 5.0
F_START_MHZ = 75.0
F_END_MHZ = 125.0
NUM_CHANNELS = 4
VOXELS_PER_CHANNEL = 10000
REFRESH_RATE_HZ = 20

def process_frame():
    # 1. Blank laser beam during access time
    modulator_state = "off"
    # 2. Load x and y deflectors with frequencies for current voxel positions
    frequencies = [F_START_MHZ + (F_END_MHZ - F_START_MHZ) * (i / NUM_CHANNELS) for i in range(NUM_CHANNELS)]
    # 3. Wait for acoustic wave to travel across beam (fill time)
    # Simulate wait for ACCESS_TIME_US
    # 4. Turn on modulator for specified on-time
    modulator_state = "on"
    # 5. Display voxels (not specified in sources)
    # Render voxel data using frequencies and modulator_state
    # 6. Turn off modulator
    modulator_state = "off"

# Main loop
for _ in range(REFRESH_RATE_HZ):
    process_frame()
```

**Edge Cases and Pitfalls:**
*   **Access Time/Smearing:** Finite acoustic wave travel time causes an "access time" or "fill time" [S1, unofficial]. If the beam is not blanked during this period, image smearing occurs due to multiple frequencies in the beam path [S1, unofficial].
*   **Polarization Mismatch:** Misalignment of polarization degrades deflection efficiency [S1, unofficial]. The system solves this by maintaining vertical polarization at the input beam [S1, unofficial].
*   **Intensity Drop-off:** In single-channel systems, increasing voxels decreases on-time and overall light level [S1, unofficial]. Parallel coupling prevents this [S1, unofficial].

## Subtopics

### [Four-Channel Scanner Convergence Correction](11734-four-channel-scanner-convergence-correction.md)
Four-Channel Scanner Convergence Correction is a geometric alignment method for four-channel acousto-optic holographic displays, ensuring that four scanned laser beams intersect uniformly throughout the volumetric display space. It solves the problem of beam separation caused by the physical offset of output lenses, which would otherwise cause the beams to intersect at only a single point rather than throughout the entire volume. The method applies linear spatial offsets to the scan coordinates of channels A, B, C, and D to force uniform overlap.

### [Acousto-Optic Modulator R-Factor Analysis](11746-acousto-optic-modulator-r-factor-analysis.md)
This method evaluates the performance of an Acousto-Optic Modulator (AOM) by calculating the R-factor, defined as the ratio of the acoustical beam spread to the optical beam spread. It determines the output beam eccentricity (ellipticity) to ensure optimal diffraction efficiency and beam quality in scanned volumetric displays. It focuses on intrinsic beam shaping at the modulator stage rather than geometric alignment of multiple scanner channels.

### Four-Quadrant Helix Optical Layout
The Four-Quadrant Helix Optical Layout is an optical system design that distributes four scanner channels across four quadrants of the helix volume, enabling up to 10,000 green and 10,000 red voxels per quadrant, plus 10,000 blue voxels in one quadrant [S2, unofficial]. It differs from the single-quadrant design by making full use of the entire helix volume and improving viewability [S2, unofficial]. Red, green, and blue channels are combined using standard dichroic mirrors before projection [S2, unofficial]. Green lasers are diode-pumped Nd:YAG (532 nm), 100 mW each (one pair for channels A/B, another for C/D) [S2, unofficial]. Red lasers are helium-neon (20 mW each), one per channel [S2, unofficial]. The blue laser is argon ion (water-cooled) [S2, unofficial]. Projection optics consist of three lenses in series: Lens 1 (300 mm focal length) and Lens 3 (120 mm) provide rough expansion and focusing; Lens 2 (200 mm) acts as an intermediate relay/focusing element [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The system operates at a fixed refresh rate of 20 Hz [S1, unofficial]. The access time per deflection is 5 $\mu$sec, allowing for a time-bandwidth product of 250 [S1, unofficial].
*   **Memory/Storage:** Not given in the sources.
*   **Measured Performance:** The system supports 40,000 voxels per color at 20 Hz refresh rate [S1, unofficial].
*   **Scaling:** Scaling is achieved by coupling multiple scanners in parallel [S1, unofficial]. A four-channel system was built, doubling the voxel count compared to a 2k single-channel system by reducing beam diameter [S1, unofficial].
*   **Strengths:** Increases total voxel count without intensity drop-off [S1, unofficial]. Reduces throw distance via angular magnification [S1, unofficial]. Uses efficient laser sources in later variants [S2, unofficial].
*   **Limitations:** Requires complex optical alignment [S1, unofficial]. Limited by acoustic wave travel time (access time) [S1, unofficial]. Requires beam blanking [S1, unofficial].
*   **When to use:** When high voxel count and uniform intensity are required in a volumetric display [S1, unofficial].

## Background
The method originated with NEOS Technologies, Inc., of Melbourne, Florida, which built a four-channel 4k voxel system [S1, unofficial]. It was developed as a "Second Generation" improvement to address the bottleneck of finite acoustic wave travel time in random-access scanning [S1, unofficial]. In 1997, a design update distributed the four channels across four quadrants of the helix volume, replacing the argon ion laser with diode-pumped Nd:YAG lasers for the green output, and replacing the krypton ion laser with helium-neon lasers for the red output [S2, unofficial].

## Sources
[S1] DTIC ADA306215: Laser-Based 3-D Volumetric Display System (The Improved Second Generation)., https://archive.org/details/DTIC_ADA306215, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA358303: Improved Second-Generation 3-D Volumetric Display System. Revision 2, https://archive.org/details/DTIC_ADA358303, fetched 2026-10-26 (unofficial)
