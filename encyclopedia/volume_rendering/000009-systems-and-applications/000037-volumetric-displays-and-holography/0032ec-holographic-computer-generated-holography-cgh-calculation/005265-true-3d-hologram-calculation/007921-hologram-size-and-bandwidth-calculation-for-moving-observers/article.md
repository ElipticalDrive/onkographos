# Hologram Size and Bandwidth Calculation for Moving Observers

Also called: Observer motion compensation hologram sizing, SBP Analysis for Electroholographic Displays, SBP calculation for lateral/rotational motion, Space-Bandwidth Product Specification

## Overview
This method determines the required spatial resolution and physical size of a holographic display device to support a human observer who is free to move laterally and rotate, based on the Space-Bandwidth Product (SBP) and human visual system limitations [S1]. It sets apart from stationary observer models by explicitly calculating the geometric expansion of the hologram area and the increase in maximum spatial frequency required to compensate for observer motion, ensuring the reconstructed 3D image remains within the high-resolution viewing range of the eye [S1].

## How it works
**Inputs:**
*   $D_H$: Distance from the hologram to the observer [S1].
*   $\theta_{\max}$: Maximum local diffraction angle. For a stationary observer, this is set equal to the half-field of view ($\theta_v$) to restrict propagation angles to the high-resolution viewing range [S1].
*   $\theta_R$: Maximum rotational angle of the observer [S1].
*   $S_O$: Maximum lateral translation distance of the observer [S1].
*   $\lambda$: Wavelength of light [S1].
*   $A_{\min}$: Minimum hologram area for a stationary observer [S1].
*   $A_0$: Area of allowed 2-D transversal motion [S1].

**Outputs:**
*   $S_H$: Required hologram size (1-D extent or 2-D area) [S1].
*   $f_{\max}$: Maximum spatial frequency supported by the hologram [S1].
*   $SBP$: Space-Bandwidth Product required for the display [S1].

**Data Structures:**
The method uses scalar values for 1-D extents and area shapes for 2-D holograms, with morphological dilation applied to area sets [S1].

**Steps:**

1.  **Calculate Minimum Stationary Size ($S_{\min}$):**
    Determine the hologram extent required for a stationary observer using the maximum local diffraction angle and viewing distance:
    $$ S_{\min} = 2 \tan(\theta_{\max}) D_H \quad (2) $$
    [S1]

2.  **Calculate Maximum Spatial Frequency ($f_{\max}$):**
    Determine the bandwidth limitation based on the combined rotation and diffraction angle:
    $$ f_{\max} = \frac{\sin(\theta_R + \theta_{\max})}{\lambda} \quad (1) $$
    [S1]
    *Note: For a stationary observer ($\theta_R = 0$), this simplifies to $\sin(\theta_{\max})/\lambda$ [S1].*

3.  **Calculate Hologram Size for Motion:**
    *   **Lateral Translation Only:** If the observer moves laterally by $S_O$ without rotation:
        $$ S_H = S_{\min} + S_O \quad (3) $$
        [S1]
    *   **Rotation Only:** If the observer rotates by $\theta_R$ without lateral translation:
        Calculate the additional extent due to rotation $S_R$:
        $$ S_R = \tan(\theta_R + \theta_{\max})D_H - \frac{S_{\min}}{2} $$
        Then:
        $$ S_H = S_{\min} + 2S_R $$
        [S1]
    *   **Combined Lateral and Rotational Motion:**
        $$ S_H = S_{\min} + S_O + 2S_R $$
        [S1]

4.  **Calculate 2-D Hologram Area:**
    For 2-D holograms, the minimum hologram shape $A_H$ is obtained by morphologically dilating the minimum stationary area $A_{\min}$ by the allowed transversal motion area $A_0$:
    $$ A_H = A_{\min} \oplus A_0 $$
    where $\oplus$ denotes the morphological dilation operator [S1]. The SBP is then the product of this area and the 2-D bandwidth [S1].

5.  **Calculate Space-Bandwidth Product (SBP):**
    For the 1-D case with combined motion, the SBP is:
    $$ SBP = 2 S_H f_{\max} = 2(S_{\min} + S_O + 2S_R) \left[ \frac{\sin(\theta_R + \theta_{\max})}{\lambda} \right] $$
    [S1]

6.  **Determine Pixel Period ($\Delta p$):**
    Define $\Delta p_x$ and $\Delta p_y$ as the spatial sampling intervals (pixel pitch) used to discretize the hologram data on the SLM lattice [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_hologram_specs(D_H, theta_max_deg, theta_R_deg, S_O, lambda_nm):
    """
    Calculate hologram size, bandwidth, and SBP for a moving observer.
    
    Args:
        D_H (float): Distance from hologram to observer (meters).
        theta_max_deg (float): Maximum local diffraction angle / half-FOV (degrees).
        theta_R_deg (float): Maximum rotational angle of observer (degrees).
        S_O (float): Maximum lateral translation distance (meters).
        lambda_nm (float): Wavelength of light (nanometers).
        
    Returns:
        dict: Contains S_min, S_H, f_max, SBP_1D.
    """
    # Convert angles to radians
    theta_max = math.radians(theta_max_deg)
    theta_R = math.radians(theta_R_deg)
    lambda_m = lambda_nm * 1e-9  # Convert nm to meters
    
    # Step 1: Minimum stationary size
    S_min = 2 * math.tan(theta_max) * D_H
    
    # Step 2: Maximum spatial frequency
    f_max = math.sin(theta_R + theta_max) / lambda_m
    
    # Step 3: Hologram size for combined motion
    # Calculate S_R (additional extent due to rotation)
    S_R = math.tan(theta_R + theta_max) * D_H - (S_min / 2)
    
    # Combined size
    S_H = S_min + S_O + 2 * S_R
    
    # Step 5: SBP (1-D case)
    SBP_1D = 2 * S_H * f_max
    
    return {
        "S_min": S_min,
        "S_H": S_H,
        "f_max": f_max,
        "SBP_1D": SBP_1D
    }
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Shannon Sampling and Aliasing Condition](24149-shannon-sampling-and-aliasing-condition.md)
This variant focuses specifically on the pixelation constraints of the Spatial Light Modulator (SLM). It defines the no-aliasing condition for pixel periods $\Delta p_x, \Delta p_y$ relative to the maximum spatial frequencies $k_{x\max}, k_{y\max}$ along the x and y axes. It distinguishes between the general no-aliasing condition ($\Delta p \leq \pi/k_{\max}$) and the maximum period for exact Shannon recovery ($\Delta p = \pi/k_{\max}$). It is chosen when designing the specific pixel pitch of the SLM hardware to ensure the sampled hologram can be faithfully reconstructed via low-pass filtering.

## Operating characteristics
*   **Strengths:** Provides a rigorous physical basis for SLM specification based on human vision limits [S1].
*   **Limitations:** Planar holograms require significantly more bandwidth to support rotation compared to curved holograms, tiled SLMs, or oblique incident light sources, which can compensate for rotation more efficiently [S1].
*   **When to Use:** When specifying the hardware requirements (size, pixel pitch, bandwidth) for an electroholographic display intended for free-moving observers [S1].

## Background
The method originates from the analysis of Space-Bandwidth Product (SBP) requirements for electroholographic displays, linking the physical parameters of the human visual system (field of view, spatial resolution) to the limitations of the display device [S1]. It was developed to address the challenge of reproducing high-quality 3D images with natural color and texture while accounting for the observer's freedom of movement [S1]. The work builds on the understanding that wave propagation between parallel planes is a 2-D linear shift-invariant operation [S1].

## Sources
[S1] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26
