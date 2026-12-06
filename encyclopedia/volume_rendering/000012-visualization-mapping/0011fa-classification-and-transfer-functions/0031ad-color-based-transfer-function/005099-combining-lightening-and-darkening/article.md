# Combining Lightening and Darkening

Also called: Lightening and Darkening Combination, Transfer Function (Brightness and Darkness)

## Overview
This method customizes the appearance of volumetric rendering by applying linear brightness and darkness adjustments to input colors, or by combining separately computed lightened and darkened CIELab colors [S2][S1, unofficial]. It differs from sibling methods like [Windowing](6611-windowing.md) by operating directly on color intensity values rather than thresholding scalar data, and from [Color Composition](13205-color-composition.md) by using a specific linear transform or arithmetic mean of luminance-modified colors rather than general blending [S2][S1, unofficial].

## How it works
**Inputs:**
1. Input color $C$ (RGB or CIELab) [S2][S1, unofficial].
2. Brightness coefficient $B$ [S2].
3. Darkness subtrahend $D$ [S2].
4. Lightened color $C_L$ and darkened color $C_D$ in CIELab space [S1, unofficial].

**Outputs:**
1. Output color $C_{out}$ (RGB) [S2][S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**

**Method 1: Linear Brightness/Darkness Transform [S2]**
1. Let input color be $C_{in}$ (RGB) [S2].
2. Calculate output color using the linear function: $C_{out} = B \times (C_{in} - D)$ [S2].
3. Where $D$ is the Darkness (subtrahend) and $B$ is the Brightness (coefficient) [S2].
4. If $B > 1$, the resulting RGB values are brighter than the input [S2].

**Method 2: CIELab Lightening and Darkening Combination [S1, unofficial]**
1. Compute lightened color $C_L$ and darkened color $C_D$ in CIELab space by unsharpening luminance while maintaining saturation [S1, unofficial].
2. For darkening, use hierarchy levels 2 or 3 to avoid extra, unpleasant shadowed regions produced by lower resolution levels [S1, unofficial].
3. Transform $C_L$ from CIELab to RGB: $RGB(C_L)$ [S1, unofficial].
4. Transform $C_D$ from CIELab to RGB: $RGB(C_D)$ [S1, unofficial].
5. Combine the colors: $C_{sample} = 0.5 \times (RGB(C_L) + RGB(C_D))$ [S1, unofficial].

**Formulas:**
- Linear transform: $C_{out} = B \times (C_{in} - D)$, where $C_{in}$ is the input RGB color, $B$ is the brightness coefficient, and $D$ is the darkness subtrahend [S2].
- CIELab combination: $C_{sample} = 0.5 \times (RGB(C_L) + RGB(C_D))$, where $C_L$ and $C_D$ are the lightened and darkened CIELab colors, and $RGB(\cdot)$ converts CIELab to RGB [S1, unofficial].

**Parameters:**
- Brightness ($B$): Coefficient. Typical values not given in the sources [S2].
- Darkness ($D$): Subtrahend. Typical values not given in the sources [S2].
- Hierarchy Level for Darkening: 2 or 3 [S1, unofficial].

**Edge Cases and Pitfalls:**
- Using lower resolution levels for darkening produces extra, unpleasant shadowed regions [S1, unofficial].
- Opacity of the sample remains untouched during the lightening/darkening process [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is described as one of the very basic methods to customize the look of volumetric rendering using transfer functions [S2]. It is implemented in software such as LightningChart .NET [S2]. The CIELab-based combination approach is part of research into enhanced perception in volume visualization, specifically for emphasizing local features by modifying luminance while maintaining saturation [S1, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] VolumeModel | LightningChart .NET Docs, https://lightningchart.com/net-charts/docs/inDetail/volumetric-rendering/, fetched 2026-10-29
