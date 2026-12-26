# Quantum-Dot-Based Volumetric Display

Also called: QD Volumetric Display

## Overview
A volumetric display system that eliminates occlusion caused by electrical wiring by embedding quantum dots (QDs) in a polymer substrate, where external light irradiation excites the QDs to emit visible light spontaneously [S1]. Unlike conventional volumetric displays that use LED arrays or scattering strings, this method defines voxels via the physical placement of active material rather than internal power connections, resolving image distortion from scattering centers [S1].

## How it works
**Inputs:**
- A 3D grid of target voxels $V_{ijk}$ where $i, j, k \in \{1, \dots, N\}$ [S1].
- A set of QD types $\{S_1, S_2, \dots, S_M\}$, where each type $S_m$ has a specific emission spectrum [S1].
- An external excitation source (e.g., UV laser or projector) with wavelength $\lambda_{exc}$ [S1].

**Outputs:**
- A physical 3D display object composed of stacked polymer layers containing QD voxels [S1].
- Visible 3D images formed by the spontaneous emission of light from excited QDs when irradiated [S1].

**Data Structures:**
The display is represented as a 3D array $V$ of size $N \times N \times N$ [S1].
- $V_{ijk}$: The voxel at coordinates $(i, j, k)$ [S1].
- Value of $V_{ijk}$:
  - $0$: Empty voxel (no QDs) [S1].
  - $m \in \{1, \dots, M\}$: Voxel contains QDs of type $S_m$ [S1].
- In the prototype, $N=8$ and $M=2$ (Red and Green) [S1].

**Fabrication Steps:**
1. **Voxel Cutting:** Each solid QD block is cut into cubes of size $2.5 \text{ mm} \times 2.5 \text{ mm} \times 2.5 \text{ mm}$, referred to as 'QD voxels' [S1].
2. **Layer Arrangement:** QD voxels are arranged into a mould according to the design for a specific layer [S1]. Eight layers are prepared separately [S1].
3. **Polymer Encapsulation:** A defoamed mixture of PDMS base and curing agent is poured into the mould containing the arranged voxels [S1].
4. **Solidification:** The polymer is solidified by heating at $130^\circ\text{C}$ for approximately 3 hours [S1]. This results in one solidified layer containing the QD voxels [S1].
5. **Stacking:** The eight solidified layers are stacked to obtain the final $8 \times 8 \times 8$ voxel volumetric display [S1].

**Excitation and Emission:**
- The display is irradiated with external light (e.g., UV at $325 \text{ nm}$) [S1].
- QDs absorb energy and transition to a higher energy state, emitting visible light spontaneously [S1].
- The observed color from a specific viewpoint is the spectral sum of the light from all QDs along the line of sight [S1]. This summation is recognized as a single color by the human eye (e.g., Red + Green = Yellow) [S1].
- The 2D projections observed from the orthogonal axes are defined as:
  $$A_{ij} = \sum_{k=1}^N V_{ijk}, \quad B_{ki} = \sum_{j=1}^N V_{ijk}, \quad C_{kj} = \sum_{i=1}^N V_{ijk}$$
  where the summation represents spectral addition rather than arithmetic addition [S1].

**Pseudocode for Design Specification:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Display parameters from prototype [S1]
N = 8  # Grid dimension (8x8x8)
M = 2  # Number of QD types
QD_TYPES = {
    1: {"name": "Red", "peak_emission_nm": 629, "shift_nm": 14},
    2: {"name": "Green", "peak_emission_nm": 541, "shift_nm": 11}
}

# 3D voxel grid: V[i][j][k] stores QD type index (0 for empty)
# Indices run from 1 to N to match source notation [S1].
V = [[[0 for _ in range(N + 1)] for _ in range(N + 1)] for _ in range(N + 1)]

def fabricate_layer(layer_index, layer_design):
    """
    layer_design: list of (x, y, qd_type) tuples for voxels in this layer.
    Implements steps 2-4 of fabrication [S1].
    """
    mould = []
    for (x, y, qd_type) in layer_design:
        # Cut 2.5mm cube from solid block [S1]
        voxel = {"type": qd_type, "size_mm": 2.5}
        mould.append((x, y, voxel))
    # Pour defoamed polymer mixture into mould [S1]
    # Solidify by heating at 130°C for ~3 hours [S1]
    layer = {"voxels": mould, "solidified": True}
    return layer

def assemble_display():
    """
    Implements step 5 of fabrication [S1].
    """
    layers = []
    for z in range(1, N + 1):
        # Extract design for layer z from V
        layer_design = [(i, j, V[i][j][z]) for i in range(1, N + 1) for j in range(1, N + 1) if V[i][j][z] != 0]
        layers.append(fabricate_layer(z, layer_design))
    # Stack the eight solidified layers [S1]
    return layers

def get_emission_spectrum(qd_type_index, preceding_types):
    """
    Returns the effective emission spectrum considering polymer shift and order dependence [S1].
    """
    base_qd = QD_TYPES[qd_type_index]
    shifted_peak = base_qd["peak_emission_nm"] + base_qd["shift_nm"]
    # Order dependence: absorption/transmission coefficients alter spectrum [S1]
    # Exact absorption/transmission coefficients not given in sources.
    return {"peak_nm": shifted_peak}

def observe_viewpoint(axis, coord1, coord2):
    """
    Simulates the color observed from a specific viewpoint [S1].
    axis: 'x', 'y', or 'z'; coord1, coord2: indices 1 to N.
    Computes the spectral sum along the line of sight [S1].
    """
    accumulated_spectra = []
    if axis == 'x':
        for i in range(1, N + 1):
            qd_type = V[i][coord1][coord2]
            if qd_type != 0:
                accumulated_spectra.append(get_emission_spectrum(qd_type, []))
    elif axis == 'y':
        for j in range(1, N + 1):
            qd_type = V[coord1][j][coord2]
            if qd_type != 0:
                accumulated_spectra.append(get_emission_spectrum(qd_type, []))
    elif axis == 'z':
        for k in range(1, N + 1):
            qd_type = V[coord1][coord2][k]
            if qd_type != 0:
                accumulated_spectra.append(get_emission_spectrum(qd_type, []))
    # Spectral summation perceived as a single color by the human eye [S1]
    return {"spectra": accumulated_spectra}
```

**Parameters:**
- **Voxel Size:** $2.5 \text{ mm} \times 2.5 \text{ mm} \times 2.5 \text{ mm}$ [S1].
- **Grid Size:** $8 \times 8 \times 8$ in the prototype ($N=8$) [S1].
- **QD Types:** $M=2$ (Red, Green) in the prototype [S1].
- **Excitation Wavelength:** $325 \text{ nm}$ (UV laser) used for characterization; UV irradiation used for operation [S1].
- **Polymer:** PDMS (polydimethylsiloxane), transparent at visible wavelengths [S1].
- **Curing Temperature:** $130^\circ\text{C}$ [S1].
- **Curing Time:** $\approx 3$ hours [S1].

**Edge Cases and Pitfalls:**
- **Red Shift:** Encapsulation in PDMS causes peak emissions to shift to longer wavelengths [S1]. Red block shifts by $14 \text{ nm}$; Green block shifts by $11 \text{ nm}$ due to subtle energy flow to the polymer [S1].
- **Order Dependence:** The order of voxels relative to the excitation source affects the emitted color due to absorption and transmission coefficients [S1]. Arranging Red then Green (RG) yields a different spectrum than Green then Red (GR) [S1].
- **Spectral Shift Magnitude:** The peak photoluminescence from the green block ($541 \text{ nm}$) shifts by approximately $29\%$ when comparing RG vs GR combinations [S1].
- **Chromaticity Separation:** The distance between RG and GR emission points on the CIE chromaticity diagram is $3.56 \times 10^{-2}$ [S1]. This is distinguishable by the human eye, as the threshold for differentiation is approximately $0.5 \times 10^{-2}$ [S1].
- **Fabrication Nonuniformity:** Variance in pixel RGB values may depend on nonuniformity in voxel sizes arising from the fabrication process [S1].

## Operating characteristics
- **Occlusion:** Eliminates occlusion caused by electrical wiring, which is a significant degradation factor in conventional volumetric displays using LED arrays or scattering strings [S1].
- **Definition:** Offers ultrahigh definition due to the discrete nature of the QD voxels and lack of scattering centers [S1].
- **Color Range:** Provides a wide range of colours through the combination of different QD types (e.g., Red + Green = Yellow) [S1].
- **Viewing Angles:** Images can be viewed simultaneously from multiple orthogonal viewpoints (x, y, z axes) [S1].
- **Complexity:** The fabrication process is multi-step and requires precise alignment of layers and curing, potentially limiting scalability compared to simpler projection methods [S1].
- **Color Accuracy:** Subject to order-dependent color shifts, which must be accounted for in design to ensure consistent color perception from different angles [S1].

## Background
- **Origin:** Proposed and experimentally demonstrated by researchers at The University of Tokyo (2-11-16 Yayoi, Bunkyo-ku, Tokyo 113-8656, Japan) [S1].
- **Paper:** "Design, Implementation and Characterization of a Quantum-Dot-Based Volumetric Display" published in *Scientific Reports* (DOI: 10.1038/srep08472) [S1].
- **Motivation:** Previous volumetric displays suffered from occlusion due to electrical wiring or scattering centers, leading to significant degradation in 3D image quality [S1]. This method addresses that by using external light excitation of embedded QDs, removing the need for internal power connections [S1].

## Sources
[S1] Design, Implementation and Characterization of a Quantum-Dot-Based Volumetric Display, https://doi.org/10.1038/srep08472, fetched 2026-10-26
