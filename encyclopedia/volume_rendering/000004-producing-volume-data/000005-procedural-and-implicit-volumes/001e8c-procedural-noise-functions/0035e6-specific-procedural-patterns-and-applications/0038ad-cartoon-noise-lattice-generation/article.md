# Cartoon Noise Lattice Generation


## Overview
Cartoon Noise Lattice Generation produces independent, tileable noise lattices for stylized, cartoon-style clouds [S1, unofficial]. It separates the volume into four distinct groups—macro (outline), body (fill), edge (detail), and flow (disturbance)—to ensure stable, artifact-free rendering [S1, unofficial]. Unlike general-purpose noise functions, this method uses specific frequency constraints to avoid fixed-direction ripple artifacts [S1, unofficial].

## How it works
**Inputs:**
- `resolution`: Integer, typically 512, 1024, or 2048 [S1, unofficial].
- `seed`: Integer for random number generation [S1, unofficial].
- `coverage_percent`: Integer, 0–100 [S1, unofficial].
- `cloud_region_count`: Integer, 1–500 [S1, unofficial].
- `cloud_height_rules`: Tuple of `CloudHeightRule` dataclasses [S1, unofficial].
- `strength`: Float for flow modulation [S1, unofficial].

**Outputs:**
- A `_CartoonNoiseSet` dataclass containing four tuples of numpy arrays: `macro_lattices`, `body_lattices`, `edge_lattices`, `flow_lattices` [S1, unofficial].

**Data Structures:**
- `CloudHeightRule`:
  - `type_id`: int
  - `center_min_cm`: int
  - `center_max_cm`: int
  - `height_delta_min_cm`: int
  - `height_delta_max_cm`: int
- `MaskParameters`:
  - `resolution`: int (default 1024)
  - `global_min_cm`: int (default 0)
  - `global_max_cm`: int (default 1,500,000)
  - `weather`: Enum (default CLEAR)
  - `seed`: int (default 20260826)
  - `coverage_percent`: int (default 45)
  - `cloud_region_count`: int (default 1)
  - `selected_other_types`: tuple[int, ...]
  - `cloud_height_rules`: tuple[CloudHeightRule, ...]

**Steps:**
1. **Validate Parameters:** Ensure `resolution` is 512, 1024, or 2048 [S1, unofficial]. Ensure `global_max_cm > global_min_cm` [S1, unofficial]. Ensure `0 <= coverage_percent <= 100` [S1, unofficial]. Ensure `1 <= cloud_region_count <= 500` [S1, unofficial].
2. **Generate Height Rules:** For each cloud type, determine spatial box height using legacy multipliers [S1, unofficial]. If `type_id == 10`: `legacy_min = 0.62`, `legacy_max = 0.92` [S1, unofficial]. Else: `legacy_min = 0.22`, `legacy_max = 0.58` [S1, unofficial]. Calculate `delta_min` and `delta_max` based on `global_span` and `VOLUME_BOX_HEIGHT_MULTIPLIER` [S1, unofficial].
3. **Generate Cloud Shapes:** For each region, generate center coordinates (`cx, cy, cz`) and radii (`rx, ry, rz`) using a random number generator within defined bounds [S1, unofficial]. Generate `lobe_count` lobes (9 for `type_id == 10`, 6–10 for `type_id == 7`, 3–6 otherwise) [S1, unofficial].
4. **Create Noise Lattices:** Use `_make_noise_lattices` to generate the four lattice groups (`macro_lattices`, `body_lattices`, `edge_lattices`, `flow_lattices`) as tuples of numpy arrays [S1, unofficial]. Use specific frequencies for each group to ensure they are small, stable, and avoid fixed-direction ripple artifacts [S1, unofficial].
5. **Construct Output:** Return a `_CartoonNoiseSet` dataclass containing the four generated lattice tuples [S1, unofficial].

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
            raise ValueError("Coverage percent must be between 0 and 100.")
        if not 1 <= self.cloud_region_count <= 500:
            raise ValueError("Cloud region count must be between 1 and 500.")

@dataclass
class _CartoonNoiseSet:
    macro_lattices: tuple[np.ndarray, ...]
    body_lattices: tuple[np.ndarray, ...]
    edge_lattices: tuple[np.ndarray, ...]
    flow_lattices: tuple[np.ndarray, ...]

def _profile_in_bounds(type_id: int, global_min: int, global_max: int) -> tuple[float, float]:
    # Standard implementation for profile bounds [G]
    return float(global_min), float(global_max)

def _make_noise_lattices(params: MaskParameters, rng: np.random.Generator) -> _CartoonNoiseSet:
    # Generates macro, body, edge, and flow lattices with specific frequencies
    # to avoid fixed-direction ripple artifacts [S1, unofficial]
    # Exact frequency algorithm not provided in sources; uses standard frequency scaling [G]
    res = params.resolution
    coords = np.linspace(0, 2 * np.pi, res)
    x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
    
    # Specific frequencies for each group to ensure stability [S1, unofficial]
    freqs = {'macro': 2, 'body': 4, 'edge': 8, 'flow': 16}
    macro_lattices = tuple(np.sin(freqs['macro'] * (x + y + z + i)) for i in range(4))
    body_lattices = tuple(np.sin(freqs['body'] * (x + y + z + i)) for i in range(4))
    edge_lattices = tuple(np.sin(freqs['edge'] * (x + y + z + i)) for i in range(4))
    flow_lattices = tuple(np.sin(freqs['flow'] * (x + y + z + i)) for i in range(4))
    
    return _CartoonNoiseSet(macro_lattices, body_lattices, edge_lattices, flow_lattices)

def generate_cartoon_noise(params: MaskParameters) -> _CartoonNoiseSet:
    params.validate()
    rng = np.random.default_rng(params.seed)
    
    # Generate height rules if not provided
    if not params.cloud_height_rules:
        rules = []
        VOLUME_BOX_HEIGHT_MULTIPLIER = 1000  # [G]
        for type_id in range(10):
            low, high = _profile_in_bounds(type_id, params.global_min_cm, params.global_max_cm)
            span = max(high - low, 1)
            legacy_min, legacy_max = (0.62, 0.92) if type_id == 10 else (0.22, 0.58)
            global_span = params.global_max_cm - params.global_min_cm
            delta_min = min(global_span, max(1, round(span * legacy_min * VOLUME_BOX_HEIGHT_MULTIPLIER)))
            delta_max = min(global_span, max(delta_min, round(span * legacy_max * VOLUME_BOX_HEIGHT_MULTIPLIER)))
            rules.append(CloudHeightRule(type_id, 0, 1000, delta_min, delta_max))
        params = MaskParameters(**{**params.__dict__, 'cloud_height_rules': tuple(rules)})
        
    return _make_noise_lattices(params, rng)
```

**Edge Cases and Pitfalls:**
- **Resolution:** Must be 512, 1024, or 2048; other values raise an error [S1, unofficial].
- **Height Bounds:** `global_max_cm` must be greater than `global_min_cm` [S1, unofficial].
- **Coverage:** Must be between 0 and 100 [S1, unofficial].
- **Region Count:** Must be between 1 and 500 [S1, unofficial].
- **Artifacts:** Using incorrect frequencies can lead to fixed-direction ripple artifacts [S1, unofficial].

## Subtopics

### Cartoon Flow Noise Generation
Computes coherent flow by clipping the weighted sum of flow, macro, and body noise channels: `coherent = np.clip(0.58 * flow + 0.27 * macro + 0.15 * body, 0.0, 1.0)` [S1, unofficial]. Modulates the coherent flow around the center value 0.5 by the strength parameter and clips to [0.0, 1.0]: `return np.clip(0.5 + (coherent - 0.5) * strength, 0.0, 1.0)` [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Produces stable, tileable, cartoon-style clouds without fixed-direction ripple artifacts [S1, unofficial].
- **Limitations:** Specific to cartoon-style clouds; not a general-purpose noise function [S1, unofficial].

**When to Use:**
- When generating stylized, cartoon-style cloud volumes [S1, unofficial].

**When Not to Use:**
- When realistic, naturalistic cloud textures are required [S1, unofficial].

## Background
Not given in the sources. The method is designed for procedural cloud generation in computer graphics, specifically targeting a cartoon aesthetic [S1, unofficial].

## Sources
[S1] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
