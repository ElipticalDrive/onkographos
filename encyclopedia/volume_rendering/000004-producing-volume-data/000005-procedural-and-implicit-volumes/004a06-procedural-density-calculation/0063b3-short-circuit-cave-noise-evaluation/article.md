# Short-circuit Cave Noise Evaluation

Also called: Deterministic fixed-point cave density field optimization, Lazy cave generation sampling

## Overview
Short-circuit Cave Noise Evaluation is an optimization for procedural cave generation that avoids computing the second trilinear noise field when the first band check fails, reducing per-voxel generation cost [S1, unofficial]. It differs from eager evaluation by deferring `field_b` computation until `cond_a` passes, leveraging short-circuit logic to skip expensive trilinear sampling in the common case where `band_a` fails [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A 3D chunk of voxels (typically $32 \times 32 \times 32$) [S1, unofficial].
- **Output**: A boolean `tunnel` value for each solid voxel indicating if it should be carved [S1, unofficial].

**Data Structures**
- **Chunk**: A 3D array of voxels. Each voxel is processed if it is "solid" (i.e., not already determined to be air or outside the surface-roof/bedrock-floor bounds) [S1, unofficial].
- **Noise Fields**: Two trilinear noise fields, `field_a` and `field_b` [S1, unofficial]. Each field requires 8 hash samples for trilinear interpolation [S1, unofficial].
- **Constants**:
  - `NOISE_MID`: Reference value for band checks, relative to the full 0-65535 hash range [S1, unofficial].
  - `hash_samples`: Fixed at 8 [S1, unofficial].

**Steps**
1. Iterate over every voxel in the chunk.
2. Check if the voxel is solid (past surface-roof and bedrock-floor checks). If not, skip [S1, unofficial].
3. Evaluate `cond_a` using `field_a`.
   - `cond_a` is a narrow band check around `NOISE_MID` relative to the 0-65535 hash range [S1, unofficial].
4. If `cond_a` fails:
   - Skip computing `field_b`.
   - Set `tunnel = false`.
5. If `cond_a` passes:
   - Compute `field_b` (8 hash samples) [S1, unofficial].
   - Evaluate `cond_b` using `field_b` (same narrow band check logic as `cond_a`) [S1, unofficial].
   - Set `tunnel = cond_a && cond_b` [S1, unofficial].

**Formula**
$$ tunnel = cond_a \land cond_b $$
where `cond_a` and `cond_b` are narrow band checks around `NOISE_MID` relative to the full 0-65535 hash range [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_cave_noise(chunk, NOISE_MID):
    """
    Evaluates cave noise for a chunk using short-circuit evaluation.
    chunk: 3D array of voxels, each with an 'is_solid' flag.
    NOISE_MID: Reference value for band checks.
    Returns: 3D array of booleans 'tunnel'.
    """
    tunnel_map = [[[False for _ in range(32)] for _ in range(32)] for _ in range(32)]
    
    for x in range(32):
        for y in range(32):
            for z in range(32):
                voxel = chunk[x][y][z]
                if not voxel.is_solid:
                    continue
                
                # Evaluate first noise field
                field_a = compute_trilinear_noise(x, y, z, 8)
                cond_a = is_narrow_band(field_a, NOISE_MID)
                
                if not cond_a:
                    # Short-circuit: skip field_b
                    tunnel_map[x][y][z] = False
                else:
                    # Compute second noise field only if cond_a passed
                    field_b = compute_trilinear_noise(x, y, z, 8)
                    cond_b = is_narrow_band(field_b, NOISE_MID)
                    tunnel_map[x][y][z] = cond_a and cond_b
                    
    return tunnel_map

def compute_trilinear_noise(x, y, z, hash_samples):
    """
    Computes a trilinear noise field value at (x, y, z) using hash_samples.
    Returns a value in the 0-65535 range.
    """
    # Generate 8 deterministic hash samples for the voxel cell corners [G]
    samples = [(x * 73856093 ^ y * 19349663 ^ z * 83492791 ^ i * 13) & 0xFFFF for i in range(8)]
    # Trilinear interpolation weights based on fractional coordinates [G]
    fx, fy, fz = x % 1.0, y % 1.0, z % 1.0
    w000 = (1-fx)*(1-fy)*(1-fz)
    w100 = fx*(1-fy)*(1-fz)
    w010 = (1-fx)*fy*(1-fz)
    w110 = fx*fy*(1-fz)
    w001 = (1-fx)*(1-fy)*fz
    w101 = fx*(1-fy)*fz
    w011 = (1-fx)*fy*fz
    w111 = fx*fy*fz
    # Interpolate and scale to 0-65535 range [G]
    return int((w000*samples[0] + w100*samples[1] + w010*samples[2] + w110*samples[3] +
                w001*samples[4] + w101*samples[5] + w011*samples[6] + w111*samples[7]) * 65535)

def is_narrow_band(value, NOISE_MID):
    """
    Checks if value is in a narrow band around NOISE_MID.
    """
    # Standard narrow band check: value must be within a small epsilon of NOISE_MID [G]
    epsilon = 500  # Typical narrow band width relative to 0-65535 range
    return abs(value - NOISE_MID) <= epsilon
```

**Parameters**
- `NOISE_MID`: Reference value for band checks, relative to the full 0-65535 hash range [S1, unofficial].
- `hash_samples`: Number of samples per trilinear noise field, fixed at 8 [S1, unofficial].

**Edge Cases and Pitfalls**
- **Eager Evaluation**: Computing `field_b` before the logical AND operator causes unnecessary computation even when `cond_a` fails, as seen in the initial Rust implementation [S1, unofficial].
- **Chunk Generation Cost**: Chunk generation runs on every solid voxel past surface-roof and bedrock-floor checks, making the noise evaluation the single largest cost during generation [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Reduced from $O(V)$ with unconditional dual-field evaluation to $O(V)$ with short-circuit evaluation, where $V$ is the number of solid voxels per chunk [S1, unofficial]. The constant factor is significantly reduced because `field_b` is often skipped [S1, unofficial].
- **Memory Complexity**: Memory layout remains unchanged [S1, unofficial].
- **Strengths**: Significantly reduces per-voxel generation cost by avoiding expensive trilinear sampling in the common case where `band_a` fails [S1, unofficial].
- **Limitations**: The optimization is specific to the cave generation logic and does not apply to other procedural volume generation methods [S1, unofficial].
- **When to Use**: Use when generating procedural caves in voxel worlds, especially when performance is critical and the majority of voxels do not form tunnels [S1, unofficial].

## Background
Short-circuit Cave Noise Evaluation was introduced in the TEKNIK project to address performance issues in procedural cave generation [S1, unofficial]. The optimization was identified as the main cause of lag on both surface and underground chunks, as even surface-area chunks with no visible caves paid the per-voxel cost during generation [S1, unofficial]. The fix was applied to both GDScript and Rust implementations, with GDScript serving as the parity reference [S1, unofficial].

## Sources
[S1] Build the procedural voxel world foundation, https://github.com/wolferd-wolf/TEKNIK/pull/1, fetched 2026-10-27 (unofficial)
