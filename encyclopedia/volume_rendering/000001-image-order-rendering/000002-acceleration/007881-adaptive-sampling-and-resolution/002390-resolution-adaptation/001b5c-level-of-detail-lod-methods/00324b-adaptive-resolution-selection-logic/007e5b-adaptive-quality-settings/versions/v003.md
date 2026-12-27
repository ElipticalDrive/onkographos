# Adaptive Quality Settings
Also called: Quality Settings
## Overview
Adaptive Quality Settings is a volume rendering configuration that selects between discrete quality presets to manage visual output and interactivity [S1, unofficial]. It differs from [Adaptive Resolution Selection Logic](6726-adaptive-resolution-selection-logic.md) by using global mode selection (Normal, Adaptive, Maximum) rather than dynamic per-pixel or per-tile resolution adaptation [S1, unofficial].
## Shared principles
The family operates on a discrete set of quality presets that modify the rendering pipeline [S1, unofficial]. The core mechanism involves selecting a rendering mode that dictates how sampling and anti-aliasing are handled [G].
1. **Normal Mode**: Optimized for interactivity; preferred over Adaptive for most cases because Adaptive yields a poorer image [S1, unofficial].
2. **Maximum Mode**: Optimized for final output; removes Moiré patterns without adding noise [S1, unofficial].
The selection logic is user-driven, switching between these modes based on the use case (interactive exploration vs. final visualization) [G]. No algorithmic steps or formulas are defined in the sources; the method functions as a configuration toggle [G].
## Subtopics

### Normal Quality
A preset optimized for interactivity. It sets it apart by prioritizing speed over artifact elimination, making it the preferred choice for most interactive exploration cases [S1, unofficial]. [Normal Quality](normal-quality.md)

### Adaptive Quality
A preset that yields a poorer image compared to Normal. It sets it apart by attempting adaptive techniques that degrade visual quality, making it generally unsuitable for most cases [S1, unofficial]. [Adaptive Quality](adaptive-quality.md)

### Maximum Quality
A preset optimized for final output. It sets it apart by removing Moiré patterns without adding noise, making it the choice for final rendering and animations [S1, unofficial]. [Maximum Quality](maximum-quality.md)

## Background
The concept of "Adaptive Quality Settings" as a named feature appears in the context of the 3D Slicer software ecosystem [G]. The terminology and specific behavior descriptions (Normal vs. Maximum, Moiré removal without noise) are documented in community support forums [S1, unofficial].
## Sources
[S1] Volume rendering - staircase artifacts - Support, https://discourse.slicer.org/t/volume-rendering-staircase-artifacts/14666, fetched 2026-11-05 (unofficial)
