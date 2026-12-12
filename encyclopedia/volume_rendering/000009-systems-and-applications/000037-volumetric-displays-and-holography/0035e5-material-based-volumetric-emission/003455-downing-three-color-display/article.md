# Downing Three-Color Display

Also called: Solid-State Upconversion Volumetric Display, Two-photon absorption volumetric display, Two-photon upconversion, Volumetric Display (Two-Photon Upconversion)

## Overview
The Downing Three-Color Display is a volumetric 3D imaging technique that generates colored voxels by intersecting two scanning infrared laser beams within a rare-earth ion doped glass medium [S1, S2, S3, unofficial]. It solves the problem of depth perception in 2D displays by creating true 3D pictures where the eye can perform ocular accommodation and view the image from any angle [S1, unofficial]. Unlike its siblings, which rely on physical placement of emitters or static scattering media, this method uses the nonlinear optical property of two-step upconversion fluorescence to address voxels only at the precise intersection of two independent light sources [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two independently scanned infrared laser beams (typically 800 nm and 1,550 nm) and a display medium consisting of rare-earth ion doped glass [S3, unofficial].
*   **Output:** A 3D volumetric image composed of fluorescent voxels visible to the human eye, with colors determined by the dopant material [S1, S3, unofficial].

**Data Structures:**
The display medium is structured as a stack of thin glass layers rather than a single monolithic block [S1, unofficial].
*   **Layer Composition:** Each layer is doped with a specific rare-earth element to produce a primary color [S1, unofficial].
    *   **Red Layer:** Doped with Praseodymium (Pr) [S1, unofficial].
    *   **Green Layer:** Doped with Erbium (Er) [S1, unofficial].
    *   **Blue Layer:** Doped with Thulium (Tm) [S1, unofficial].
*   **Host Material:** The glass host is ZBLAN (ZrF4-BaF2-LaF3-AlF3-NaF), a fluorozirconate glass transparent to visible light [S2, unofficial].
*   **Arrangement:** Layers are alternately doped to prevent cross-talk between colors [S1, unofficial].

**Algorithm:**
The system addresses voxels using a two-step excitation process [S1, S2, unofficial]. The following steps describe the physical mechanism and the scanning logic [S1, unofficial].
1.  **Beam Intersection:** Two infrared laser beams are directed into the display volume [S1, unofficial]. Their paths are controlled by scanners (galvanometers or similar) to intersect at a specific 3D coordinate $(x, y, z)$ [S2, unofficial].
2.  **First Excitation:** An active ion in the glass, initially at energy level $E_1$, absorbs a photon from the first infrared beam (wavelength $\lambda_{12}$) [S1, unofficial]. This excites the ion to energy level $E_2$ [S1, unofficial].
    *   The ion remains at $E_2$ for a lifetime $t_2$ [S1, unofficial].
3.  **Second Excitation:** If the second infrared beam (wavelength $\lambda_{23}$) illuminates the ion while it is still at $E_2$ (i.e., within time $t_2$), the ion absorbs a second photon and is further excited to energy level $E_3$ [S1, unofficial].
    *   Note: Either laser beam alone is insufficient to cause visible fluorescence; the nonlinearity ensures that emission only occurs at the intersection [S2, unofficial].
4.  **Emission:** The ion remains at $E_3$ for a lifetime $t_3$, then relaxes back to the ground state $E_1$, emitting a photon of visible light [S1, unofficial].
5.  **Scanning:** The intersection point of the two beams is scanned throughout the volume to draw the 3D pattern [S1, unofficial].
6.  **Refresh:** To maintain a steady image, the voxels must be refreshed faster than the human eye's flicker fusion threshold (approx. 15 Hz) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def downing_display_scan(laser_wavelengths, glass_layers, target_voxels):
    """
    Simulates the scanning logic of the Downing Three-Color Display.
    laser_wavelengths: tuple of (lambda1, lambda2) in nm, e.g., (800, 1550) [S3, unofficial]
    glass_layers: list of dicts with keys 'z_min', 'z_max', 'dopant'
    target_voxels: list of (x, y, z) tuples to illuminate
    """
    lambda1, lambda2 = laser_wavelengths
    dopant_to_color = {'Pr': 'Red', 'Er': 'Green', 'Tm': 'Blue'} # [S1, unofficial]

    for voxel in target_voxels:
        x, y, z = voxel
        # Locate the glass layer containing this z-coordinate
        layer = None
        for l in glass_layers:
            if l['z_min'] <= z < l['z_max']:
                layer = l
                break
        if layer is None:
            continue

        dopant = layer['dopant']
        # Hardware directs two laser beams to intersect at (x, y, z) [S2, unofficial]
        # The two-step upconversion process occurs only at this intersection [S1, S2, unofficial]
        # 1. Ion at E1 absorbs photon from lambda1 -> excited to E2 (lifetime t2)
        # 2. Ion at E2 absorbs photon from lambda2 -> excited to E3 (lifetime t3)
        # 3. Ion at E3 relaxes to E1 -> emits visible light [S1, unofficial]
        color = dopant_to_color.get(dopant, 'Unknown')
        # In practice, linear arrays refresh voxels frequently to avoid glass damage [S1, unofficial]
        # and maintain a refresh rate > 15 Hz to prevent flicker [S2, unofficial]
        pass
```

**Parameters:**
*   **Excitation Wavelengths:** 800 nm and 1,550 nm [S3, unofficial].
*   **Dopants:** Praseodymium (Red), Erbium (Green), Thulium (Blue) [S1, unofficial].
*   **Host Material:** ZBLAN glass (ZrF4-BaF2-LaF3-AlF3-NaF) [S2, unofficial].
*   **Refresh Rate:** > 15 Hz to appear steady to the human eye [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Glass Damage:** High power required for single-pair scanning to achieve video rates exceeds the damage threshold of most glasses [S1, unofficial]. This is mitigated by using linear arrays of infrared diode lasers to refresh voxels more frequently with lower individual power [S1, unofficial].
*   **Cross-talk:** Using a single large fully doped volume causes cross-talk between colors [S1, unofficial]. The solution is stacking thin layers of alternately doped glass [S1, unofficial].
*   **Color Limitation:** Displaying multiple colors requires different lasers and screen materials, limiting flexibility [S2, unofficial].
*   **Scale-up:** Existing prototypes were limited to sizes of a few inches (e.g., a one-inch cube) [S2, unofficial].

## Subtopics

### [SHG-based Volumetric Display](22015-shg-based-volumetric-display.md)
A volumetric display technique that generates 3D images by rapidly scanning the focal point of a near-infrared laser inside a transparent composite material containing dispersed nonlinear optical (NLO) crystals. The NLO crystals generate visible light via Second-Harmonic Generation (SHG), creating localized, isotropic emission spots (voxels) without ghost images. Unlike the Downing method, which relies on two-step fluorescence from rare-earth ions, this method uses the instantaneous nonlinear optical response of SHG to achieve ultrafast emission and full-color purity.

### Gas Medium Upconversion Volumetric Display
A volumetric 3D display using the intersection of two laser beams in an atomic vapor (e.g., rubidium vapor) to cause two-step excitation and subsequent omnidirectional fluorescence at the intersection point [S2, unofficial]. Two lasers are directed via mirrors and x–y scanners toward an enclosure where they intersect at 90° [S2, unofficial]. Either laser alone causes no visible fluorescence; only where both are incident on the same gas atoms does two-step excitation result in fluorescence [S2, unofficial]. The image must be drawn faster than ~15 Hz to appear steady [S2, unofficial]. Implementation difficulties include the requirement for a vacuum chamber, temperature maintenance, voxel number limitation by scanner speed, and laser eye-safety concerns [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The frame rate is limited by the scanning speed of the lasers and the refresh rate required to maintain image stability (>15 Hz) [S2, unofficial].
*   **Memory Complexity:** Not applicable in the traditional sense, as the image is generated optically in real-time [S1, unofficial]. However, the system requires precise synchronization of laser arrays and scanners [S1, unofficial].
*   **Measured Performance:** A prototype system developed at Stanford created 3D color pictures in a one-inch cube [S1, unofficial].
*   **Scaling:** Scale-up capability is limited; existing prototypes had sizes of only a few inches [S2, unofficial].
*   **Strengths:**
    *   Allows ocular accommodation (eye can focus at different depths) [S1, unofficial].
    *   Viewable from any angle [S1, unofficial].
    *   No moving parts within the display volume itself [S2, unofficial].
*   **Limitations:**
    *   High cost (estimated $80,000 for a ten-inch cube) [S1, unofficial].
    *   Limited color flexibility (requires different lasers/materials for different colors) [S2, unofficial].
    *   Glass damage risk at high power densities [S1, unofficial].
*   **When to use:** Applications requiring true 3D depth perception without glasses, such as medical imaging (MRI, CAT) visualization or CAD review [S1, unofficial].
*   **When not to use:** Large-scale public displays due to cost and size limitations [S1, S2, unofficial].

## Background
The concept was introduced by Downing in 1996, building on early proposals from the 1970s that lacked suitable excitation sources or materials [S1, unofficial]. The solution came from the fiber optic industry's development of high-quality rare-earth ion doped glasses [S1, unofficial]. A prototype system was developed at Stanford University [S1, unofficial]. The technique is also referenced in works by Lewis et al. and Langhans et al. [S2, unofficial].

## Sources
[S1] "Volumetric Display", https://web.archive.org/web/20050909205829/http://www.stanford.edu/~matteoja/volume.html, fetched 2026-10-26 (unofficial)
[S2] Three-dimensional display technologies, https://pmc.ncbi.nlm.nih.gov/articles/PMC4269274, fetched 2026-10-29 (unofficial)
[S3] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
