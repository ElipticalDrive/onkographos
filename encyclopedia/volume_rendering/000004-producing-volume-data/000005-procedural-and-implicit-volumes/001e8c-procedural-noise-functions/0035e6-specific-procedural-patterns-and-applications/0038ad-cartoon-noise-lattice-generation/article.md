# Cartoon Noise Lattice Generation
## Overview
Cartoon Noise Lattice Generation produces independent, tileable noise lattices for cartoon-style clouds, separating the signal into macro (outline), body (fill), edge (detail), and flow (disturbance) groups [S1, unofficial]. It differs from general procedural noise by enforcing specific frequency constraints to ensure stability and avoid fixed-direction ripple artifacts, and by combining these distinct lattices to create coherent flow patterns [S1, unofficial].

## How it works
**Inputs:**
- `MaskParameters`: A dataclass containing `resolution` (int, must be 512, 1024, or 2048), `global_min_cm` (int), `global_max_cm` (int), `weather` (enum), `seed` (int), `coverage_percent` (int, 0–100), `cloud_region_count` (int, 1–500), `selected_other_types` (tuple of ints), and `cloud_height_rules` (tuple of `CloudHeightRule`) [S1, unofficial].
- `CloudHeightRule`: A dataclass with `type_id` (int), `center_min_cm` (int), `center_max_cm` (int), `height_delta_min_cm` (int), and `height_delta_max_cm` (int) [S1, unofficial].

**Outputs:**
- `_CartoonNoiseSet`: A dataclass containing four tuples of numpy arrays: `macro_lattices`, `body_lattices`, `edge_lattices`, and `flow_lattices` [S1, unofficial].

**Data Structures:**
- `MaskParameters`: Stores global generation constraints and validates that resolution is valid, height bounds are ordered, and coverage is within range [S1, unofficial].
- `CloudHeightRule`: Defines spatial box constraints for specific cloud types [S1, unofficial].

**Steps:**
1. **Initialize Parameters:** Create a `MaskParameters` instance with the desired resolution, seed, and cloud configuration, then validate inputs [S1, unofficial].
2. **Generate Height Rules:** For each cloud type, determine its vertical span [S1, unofficial]. If a `CloudHeightRule` is provided, use its center and delta bounds [S1, unofficial]. Otherwise, calculate bounds using legacy multipliers: for `type_id == 10`, `legacy_min = 0.62` and `legacy_max = 0.92`; for other types, `legacy_min = 0.22` and `legacy_max = 0.58` [S1, unofficial]. Calculate `delta_min` and `delta_max` based on the global span and `VOLUME_BOX_HEIGHT_MULTIPLIER` (constant, value not given in sources) [S1, unofficial].
3. **Generate Lattices:** Call `_make_noise_lattices` with specific frequencies for each group (macro, body, edge, flow) to generate the tuples of numpy arrays [S1, unofficial]. The frequencies are chosen to be small and stable, preventing fixed-direction ripple artifacts [S1, unofficial].
4. **Construct Output:** Return the `_CartoonNoiseSet` containing the four lattice tuples [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from dataclasses import dataclass
from enum import Enum

class Weather(Enum):
    CLEAR = 0

@dataclass(frozen=True)
class CloudHeightRule:
    type_id: int
    center_min_cm: int
    center_max_cm: int
    height_delta_min_cm: int
    height_delta_max_cm: int

@dataclass(frozen=True)
class MaskParameters:
    resolution: int = 1024
    global_min_cm: int = 0
    global_max_cm: int = 1_500_000
    weather: Weather = Weather.CLEAR
    seed: int = 20260826
    coverage_percent: int = 45
    cloud_region_count: int = 1
    selected_other_types: tuple[int, ...] = ()
    cloud_height_rules: tuple[CloudHeightRule, ...] = ()

    def validate(self) -> None:
        if self.resolution not in (512, 1024, 2048):
            raise ValueError("Resolution must be 512, 1024, or 2048.")
        if self.global_max_cm <= self.global_min_cm:
            raise ValueError("Max height must be greater than min height.")
        if not 0 <= self.coverage_percent <= 100:
            raise ValueError("Coverage must be between 0 and 100.")
        if not 1 <= self.cloud_region_count <= 500:
            raise ValueError("Cloud region count must be between 1 and 500.")

@dataclass(frozen=True)
class _CartoonNoiseSet:
    macro_lattices: tuple[np.ndarray, ...]
    body_lattices: tuple[np.ndarray, ...]
    edge_lattices: tuple[np.ndarray, ...]
    flow_lattices: tuple[np.ndarray, ...]

def _profile_in_bounds(type_id: int, global_min: int, global_max: int) -> tuple[float, float]:
    """Returns low and high bounds for a cloud type."""
    # Sources do not provide the implementation.
    return 0.0, 1.0

def _make_noise_lattices(params: MaskParameters, rng: np.random.Generator) -> _CartoonNoiseSet:
    """Generates the four lattice tuples with specific frequencies."""
    # Sources do not provide the exact frequency values or noise generation algorithm.
    macro_lattices = tuple(np.zeros((params.resolution, params.resolution, params.resolution)) for _ in range(1))
    body_lattices = tuple(np.zeros((params.resolution, params.resolution, params.resolution)) for _ in range(1))
    edge_lattices = tuple(np.zeros((params.resolution, params.resolution, params.resolution)) for _ in range(1))
    flow_lattices = tuple(np.zeros((params.resolution, params.resolution, params.resolution)) for _ in range(1))
    return _CartoonNoiseSet(macro_lattices, body_lattices, edge_lattices, flow_lattices)

def generate_cartoon_noise(params: MaskParameters) -> _CartoonNoiseSet:
    params.validate()
    rng = np.random.default_rng(params.seed)
    # Populate cloud_height_rules if not provided using legacy multipliers (0.62/0.92 for type 10, 0.22/0.58 for others)
    # Logic not provided in sources.
    return _make_noise_lattices(params, rng)
```

**Edge Cases and Pitfalls:**
- Resolution must be exactly 512, 1024, or 2048; other values raise an error [S1, unofficial].
- `global_max_cm` must be greater than `global_min_cm` [S1, unofficial].
- `coverage_percent` must be between 0 and 100 [S1, unofficial].
- Fixed-direction ripple artifacts are avoided by using specific, small frequencies for lattice generation [S1, unofficial].

## Subtopics

### Cartoon Flow Noise Generation
This variant computes a coherent flow field by combining the flow, macro, and body noise channels [S1, unofficial]. It clips the weighted sum `0.58 * flow + 0.27 * macro + 0.15 * body` to [0.0, 1.0], then modulates the result around the center value 0.5 by a `strength` parameter, clipping the final output to [0.0, 1.0] [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Produces stable, tileable lattices suitable for cartoon-style rendering and avoids visual artifacts like fixed-direction ripples [S1, unofficial].
- **Limitations:** Limited to specific resolutions (512, 1024, 2048) and relies on hardcoded legacy multipliers for height rules if not explicitly configured [S1, unofficial].
- **When to use:** When generating procedural cartoon clouds with distinct macro, body, edge, and flow components [S1, unofficial].
- **When not to use:** When realistic, physically-based cloud simulation is required, or when resolutions other than 512, 1024, or 2048 are needed [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
