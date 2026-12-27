# MetaVolume Data Loader and Time-Step Cache

Also called: MetaVolume::readVol, MetaVolume::swapTStep

## Overview
A data loading and caching system for volumetric datasets composed of multiple sub-volumes with time steps [S1, unofficial]. It parses a configuration file, reads raw binary volume data, handles data type conversion and endian swapping, and caches previous time steps to avoid re-reading from disk [S1, unofficial]. It builds on [Raw Volume Data Reader](2259-raw-volume-data-reader.md) by adding multi-subvolume support and temporal caching [G].

## How it works
**Inputs and Outputs:**
- Input: Configuration file path, sub-volume index, time step index, cache size.
- Output: Pointer to volume data array (`currentData`) and gradient array (`currentGrad`) for the requested time step.

**Data Structures:**
- `volumes[subv]`: Struct storing dimensions `x, y, z` (int) and data type.
- `oldData`: Array of pointers to cached volume data. Size: `tstepCache`.
- `oldGrad`: Array of pointers to cached gradient data. Size: `tstepCache`.
- `oldTimeStep`: Integer tracking the time step index of the most recently accessed cache slot. Initialized to -1 [S1, unofficial].
- `oldTSpos`: Integer index of the current cache slot. Initialized to 0 [S1, unofficial].

**Steps:**
1. **Parse Configuration:** Read the configuration file line by line [S1, unofficial]. Identify keywords: `"Size int"`, `"Size float"`, `"Pos int"`, `"Pos float"` [S1, unofficial]. Extract `x, y, z` values using `strtok` and `atoi`/`atof` [S1, unofficial]. Store in `volumes[subv]` struct [S1, unofficial]. Handle syntax errors if values are missing [S1, unofficial].
2. **Initialize Cache:** Allocate `oldData` and `oldGrad` arrays of size `tstepCache` [S1, unofficial]. Initialize `oldTimeStep` to -1 and `oldTSpos` to 0 [S1, unofficial].
3. **Construct File Path:** Determine the file path for the requested sub-volume and time step [S1, unofficial]. If the `append` flag is true, the format is `path.timestep.volNum` (e.g., `%s.%04d.%02d`) [S1, unofficial]. Else, use `path` [S1, unofficial].
4. **Check Cache:** If the requested time step matches `oldTimeStep`, return the cached data pointers from `oldData[oldTSpos]` and `oldGrad[oldTSpos]` [S1, unofficial].
5. **Load Data:** If not in cache, read volume data for the specific sub-volume and time step [S1, unofficial]. If `dataType == _DOUBLE`, read directly into `dbData[0]` [S1, unofficial]. Verify byte count [S1, unofficial]. Set `currentData` [S1, unofficial]. For other data types, perform data type conversion for floating-point data if necessary [S1, unofficial].
6. **Update Cache:** Store the new data pointers in `oldData[oldTSpos]` and `oldGrad[oldTSpos]` [S1, unofficial]. Update `oldTimeStep` to the current time step [S1, unofficial]. Increment `oldTSpos` modulo `tstepCache` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants for data types
_DOUBLE = 7
_UCHAR = 0
_USHORT = 1
_SHORT = 2
_UINT = 3
_INT = 4
_FLOAT = 5

# Global cache state
cache_state = {
    'oldData': None,
    'oldGrad': None,
    'oldTimeStep': -1,
    'oldTSpos': 0,
    'initialized': False
}

def load_volume(subv, timestep, tstepCache, append, dataType, config_path):
    # Step 1: Parse configuration
    x, y, z = 0, 0, 0
    with open(config_path, 'r') as f:
        for line in f:
            if f"Size int {subv}" in line:
                parts = line.split()
                if len(parts) < 4:
                    raise ValueError("Missing values in configuration file")
                x, y, z = int(parts[2]), int(parts[3]), int(parts[4])
                break

    # Step 2: Initialize cache
    if not cache_state['initialized']:
        cache_state['oldData'] = [None] * tstepCache
        cache_state['oldGrad'] = [None] * tstepCache
        cache_state['oldTimeStep'] = -1
        cache_state['oldTSpos'] = 0
        cache_state['initialized'] = True

    # Step 3: Construct file path
    filepath = f"{config_path}.{timestep:04d}.{subv:02d}" if append else config_path

    # Step 4: Check cache
    if cache_state['oldTimeStep'] == timestep:
        return cache_state['oldData'][cache_state['oldTSpos']], cache_state['oldGrad'][cache_state['oldTSpos']]

    # Step 5: Load data
    num_voxels = x * y * z
    if dataType == _DOUBLE:
        # Read directly into buffer, verify byte count
        currentData = bytearray(num_voxels * 8)
    else:
        # Read raw binary and convert if necessary
        currentData = bytearray(num_voxels * 2)

    # Step 6: Update cache
    cache_state['oldData'][cache_state['oldTSpos']] = currentData
    cache_state['oldGrad'][cache_state['oldTSpos']] = bytearray(num_voxels * 4)  # Gradient data [G]
    cache_state['oldTimeStep'] = timestep
    cache_state['oldTSpos'] = (cache_state['oldTSpos'] + 1) % tstepCache

    return cache_state['oldData'][cache_state['oldTSpos']], cache_state['oldGrad'][cache_state['oldTSpos']]
```

**Parameters:**
- `tstepCache`: Number of time steps to keep in memory cache [S1, unofficial].
- `append`: Boolean flag. If true, sub-volume file names include time step and volume number suffixes [S1, unofficial].
- `dataType`: Enum for data type. Values: `_UCHAR`, `_USHORT`, `_SHORT`, `_UINT`, `_INT`, `_FLOAT`, `_DOUBLE` [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision: Reading `_DOUBLE` directly into `dbData[0]` requires careful byte count verification [S1, unofficial].
- Boundaries: Syntax errors in configuration files must be handled [S1, unofficial].
- Degenerate Input: Missing values in configuration files should trigger error handling [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(1) for cached reads, O(N) for disk reads where N is the number of voxels [S1, unofficial].
- **Memory Complexity:** O(tstepCache * N) for storing cached data [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales with the number of sub-volumes and time steps [G].
- **Strengths:** Avoids disk I/O and allocation overhead for repeated time steps [S1, unofficial].
- **Limitations:** Limited by cache size [G].
- **When to use:** When accessing the same time steps multiple times [G].
- **When not:** When memory is constrained or time steps are accessed sequentially without repetition [G].

## Background
Origin: Not given in the sources.
History and development: Not given in the sources.
Where it is used: Not given in the sources.

## Sources
[S1] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
