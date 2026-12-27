# TSDF Dynamic Change Detection
## Overview
TSDF Dynamic Change Detection selectively resets voxel history only where camera observations have changed, rather than clearing the entire volume per frame [S1, unofficial]. It distinguishes itself from standard TSDF fusion by introducing a per-camera change detection phase that flags voxels for reset, followed by a targeted reset kernel that preserves history behind the truncation band while clearing history in front of new samples [S1, unofficial].

## How it works
### Inputs and Outputs
- **Inputs**: Current frame's camera index (assigned as `slot` via `sender::fuse_inputs`), current frame's noise data (`FrameInput::noise`), existing TSDF voxel grid, `ChangeDetectorConfig` specifying the detection mode [S1, unofficial].
- **Outputs**: Updated TSDF voxel grid with reset history for changed regions, updated change history state for the current camera's slot [S1, unofficial].

### Data Structures
The voxel grid retains the standard TSDF layout (distance, weight, color) [G]. The system maintains a per-camera change history buffer, which is zeroed out in a dedicated submit step for a camera's first Dynamic set [S1, unofficial].

### Steps
1. **Change Detection**: For the current frame, the integrator's `ChangeDetector` (associated with the camera's `slot`) performs a change test using a pixel's second sample [S1, unofficial]. If a "closed gate" is active, change tests are skipped; a set fused again is tested only once [S1, unofficial].
2. **Reset Phase**: For every frame flagged by the camera's change test, a reset kernel (`tsdf_reset.comp`) executes [S1, unofficial]. The kernel iterates over voxels along the rays flagged by the camera. Before projecting or modifying a voxel, the kernel tests the voxel's current weight; if the voxel holds no weight, the projection is skipped, as free space never gains weight under Dynamic mode [S1, unofficial]. Voxels in front of the new sample and within its truncation band are set to unobserved, while history behind the band is preserved [S1, unofficial].
3. **Fusion Phase**: Every frame's fuse operation executes in slot order [S1, unofficial]. For free space past the truncation band, the system averages in a value of $+trunc$ at a weight of $0.1 \times w_{\text{sample}}$, where $w_{\text{sample}}$ is the sample's weight [S1, unofficial]. This averaging occurs only into a voxel that already holds weight, wearing away history that no change removed without evicting existing history or making an unobserved voxel observed [S1, unofficial].
4. **Gate Management**: The gate logic is internalized in `gate_word.hpp`, where a 5 cm step behind a closed gate is not seen and the mask remains unchanged until the gate opens [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
TRUNCATION_BAND = 0.01  # Not given in the sources.
HISTORY_SIZE = 1024     # Not given in the sources.

def process_frame_dynamic(camera_index, frame_data, tsdf_grid, change_history):
    # Step 1: Change Detection
    if frame_data.mode == 1:  # DYNAMIC mode
        if camera_index not in change_history:
            change_history[camera_index] = [0.0] * HISTORY_SIZE
        
        if not is_gate_closed():
            flagged_voxels = run_change_detector(
                camera_index, 
                frame_data.second_sample, 
                change_history[camera_index]
            )
        else:
            flagged_voxels = []
    else:
        flagged_voxels = []

    # Step 2: Reset Phase
    for voxel in flagged_voxels:
        if tsdf_grid[voxel].weight > 0:
            if is_in_front_and_within_band(voxel, frame_data.sample):
                tsdf_grid[voxel].distance = 0.0
                tsdf_grid[voxel].weight = 0.0

    # Step 3: Fusion Phase
    for slot in sorted_slots():
        if slot == camera_index:
            fuse_frame(frame_data, tsdf_grid)

def fuse_frame(frame_data, tsdf_grid):
    for sample in frame_data.samples:
        voxel = project_to_voxel(sample)
        
        # Standard TSDF fusion logic...
        
        if tsdf_grid[voxel].weight > 0:
            free_space_value = +TRUNCATION_BAND
            free_space_weight = 0.1 * sample.weight
            tsdf_grid[voxel].average_in(free_space_value, free_space_weight)

def is_in_front_and_within_band(voxel, sample):
    distance = compute_distance(voxel, sample.position)
    return distance < sample.position.z and abs(distance) <= TRUNCATION_BAND

def is_gate_closed():
    # Checks internal gate_word state
    return False  # Not given in the sources.

def run_change_detector(slot, sample, history):
    # Compares current observation against previous state
    return []  # Not given in the sources.

def sorted_slots():
    # Returns camera indices in slot order
    return []  # Not given in the sources.

def project_to_voxel(sample):
    # Maps sample position to voxel grid coordinates
    return (0, 0, 0)  # Not given in the sources.

def compute_distance(voxel, position):
    # Euclidean distance
    return 0.0  # Not given in the sources.
```

### Parameters
- **Free space weight factor**: $0.1$ (one-tenth of a sample's weight) [S1, unofficial].
- **Truncation band**: Not given in the sources.
- **Check frames**: Mode selector for `ChangeDetectorConfig` [S1, unofficial].

### Edge Cases and Pitfalls
- **Missed Camera**: If a Dynamic set is missed by one camera, that camera resets nothing, potentially leading to inconsistent history between cameras [S1, unofficial].
- **Weight Testing**: Testing weight before projection is essential for performance; skipping this check leads to unnecessary computation on unobserved voxels [S1, unofficial].
- **Gate Closure**: A closed gate must correctly suppress change tests to avoid false positives [S1, unofficial].

## Operating characteristics
- **Performance**: On an M5 Max (take1, four Femto cameras, 1 cm truncation, Release build, sets 40-119), the reset time falls from 2.02 ms to 1.46 ms per set, and integrate time falls from 5.17 ms to 4.61 ms [S1, unofficial].
- **Memory**: Requires additional storage for per-camera change history, zeroed on the first Dynamic set [S1, unofficial].
- **Strengths**: Preserves history of static objects behind dynamic occluders; avoids full volume reset; optimized by skipping unobserved voxels [S1, unofficial].
- **Limitations**: Inconsistent if cameras miss frames; requires careful gate management [S1, unofficial].

## Background
This method addresses the issue of ghosting in dynamic scenes by replacing the standard clear kernel with a targeted reset kernel and introducing a change detection phase [S1, unofficial]. The implementation includes internal gate logic in `gate_word.hpp` and integrates with `TsdfIntegrator::create` and `FuserConfig` via `ChangeDetectorConfig` [S1, unofficial].

## Sources
[S1] feat(tsdf): true distance near outlines, https://github.com/taojin-6/volumetric_kit_recon/pull/318, fetched 2026-11-03 (unofficial)
