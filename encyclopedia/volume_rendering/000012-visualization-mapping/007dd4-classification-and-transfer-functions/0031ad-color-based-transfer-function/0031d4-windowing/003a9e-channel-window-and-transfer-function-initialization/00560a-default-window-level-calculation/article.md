# Default Window/Level Calculation

Also called: CT Abdomen Preset, Fixed Window Presets, Transfer Functions, Windowing, fonctions de transfert

## Overview
Default Window/Level Calculation establishes the initial window width ($W$) and window level ($L$) for volume rendering initialization [S1, unofficial]. It differs from full transfer function definition by providing a quick, modality-based initialization (e.g., a fixed CT abdomen preset) or a simple range-based formula, which is then passed to the channel window and transfer function initialization to map scalar values to colors and opacities [S1, unofficial][S2].

## How it works
**Inputs and Outputs**
- Inputs: Modality identifier (string), minimum intensity ($I_{min}$), maximum intensity ($I_{max}$), and optionally a chosen window width ($W$) for non-fixed cases.
- Output: A tuple $(W, L)$ representing the window width and window level.

**Data Structures**
None. The method operates on scalar values representing the modality type and intensity bounds.

**Steps**
1. Identify the imaging modality of the input dataset [S1, unofficial].
2. If the modality is 'CT', apply the fixed abdomen preset: set $W = 400.0$ and $L = 40.0$ [S1, unofficial].
3. For other modalities or when a fixed preset is not applied, determine $W$ (not given in the sources; typically derived from the data range or user input [G]).
4. Calculate the window level using the formula: $L = I_{min} + \frac{W}{2}$ [S1, unofficial].
5. Return $W$ and $L$ for use in the channel window and transfer function initialization [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_default_window_level(modality: str, intensity_min: float, intensity_max: float) -> tuple:
    """
    Calculate default window width and level for volume rendering initialization.
    
    Args:
        modality: String identifier of the imaging modality (e.g., 'CT', 'MR').
        intensity_min: Minimum intensity value in the dataset (e.g., min HU).
        intensity_max: Maximum intensity value in the dataset (e.g., max HU).
        
    Returns:
        A tuple (window_width, window_level).
    """
    # Step 1 & 2: Check for CT modality and apply fixed preset
    if modality == 'CT':
        return (400.0, 40.0)
    
    # Step 3: Determine window width (not given in the sources for non-CT; default to full range [G])
    window_width = intensity_max - intensity_min
    
    # Step 4: Calculate window level
    window_level = intensity_min + (window_width / 2.0)
    
    # Step 5: Return results
    return (window_width, window_level)
```

**Parameters**
- Window Width ($W$): 400.0 for the CT Abdomen preset [S1, unofficial].
- Window Level ($L$): 40.0 for the CT Abdomen preset [S1, unofficial].

**Edge Cases and Pitfalls**
- **Degenerate Range:** If $I_{min} = I_{max}$, deriving $W$ from the data range yields 0, which breaks the level calculation and subsequent linear mapping. Clamp $W$ to a positive default or require explicit input [G].
- **Modality Mismatch:** The fixed 400/40 preset is specific to CT abdomen and is not appropriate for other modalities or anatomical regions [S1, unofficial][S2].

## Subtopics

### Interactive Windowing
Allows users to adjust $W$ and $L$ via visual feedback to refine tissue contrast before saving the result as a custom preset.

### Color-Based Transfer Function
Uses the computed windowed intensity values to map to specific colors and opacities for rendering [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ for both the fixed preset and the formulaic calculation.
- **Memory Complexity:** $O(1)$.
- **Strengths:** Provides a consistent, reproducible starting point for volume rendering initialization [S1, unofficial].
- **Limitations:** The fixed preset is specific to CT abdomen and may not be optimal for other CT regions or non-CT modalities [S1, unofficial][S2].

## Background
The method is implemented in visualization tools such as `medviewer` to standardize the initial view of abdominal CT scans [S1, unofficial]. It serves as the initialization step for more complex transfer function presets in systems like OrthoRay, which define fixed HU ranges for tissues such as bone, soft tissue, vessels, lungs, and skin [S2].

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] Rendu Volumique 3D — Visualisation DICOM Accélérée par GPU dans OrthoRay, https://orthoarchives.com/fr/orthoray/docs/features/volume-rendering, fetched 2026-10-30
