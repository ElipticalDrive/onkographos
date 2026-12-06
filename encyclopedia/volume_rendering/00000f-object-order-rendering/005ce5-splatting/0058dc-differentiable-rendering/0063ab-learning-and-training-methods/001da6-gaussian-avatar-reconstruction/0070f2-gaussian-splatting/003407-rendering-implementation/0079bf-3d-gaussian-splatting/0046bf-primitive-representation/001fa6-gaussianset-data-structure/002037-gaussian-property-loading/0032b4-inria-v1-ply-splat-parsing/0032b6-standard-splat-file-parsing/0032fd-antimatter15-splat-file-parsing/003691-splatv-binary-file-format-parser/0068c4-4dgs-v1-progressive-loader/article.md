# 4DGS v1 Progressive Loader

Also called: legacy per-timestep streaming

## Overview
The 4DGS v1 Progressive Loader is a streaming parser for volumetric splat files (`.4dsplat` v1) that loads independent Gaussian blocks per timestep [S1, unofficial]. It enables rendering animated 4D Gaussian Splatting scenes in web browsers by streaming data and re-uploading textures on every timestep change [S1, unofficial]. If the server ignores Range requests, the entire file is downloaded instead [S1, unofficial]. Unlike the [4DGS v2 Spacetime Loader](23028-4dgs-v2-spacetime-loader.md), which separates static and dynamic data for continuous interpolation, this method treats each timestep as a self-contained block, requiring full texture updates when scrubbing through time [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A URL to a `.4dsplat` v1 file, an HTTP client supporting Range requests, and a callback `onTimestep(index, data)` [S1, unofficial].
*   **Output:** Parsed Gaussian data structures for each timestep, emitted sequentially via the callback [S1, unofficial].

**Data Structures:**
*   **Header (44 bytes):**
    *   Bytes 0-3: Magic string `'4DGS'` [S1, unofficial].
    *   Bytes 4-7: Version (`uint32` LE) [S1, unofficial].
    *   Bytes 8-11: Number of timesteps (`uint32` LE) [S1, unofficial].
    *   Bytes 12-15: Padding [S1, unofficial].
    *   Bytes 16-19: FPS (`float32` LE) [S1, unofficial].
    *   Bytes 20-43: Bounding box (6 `float32` LE: `min_x, min_y, min_z, max_x, max_y, max_z`) [S1, unofficial].
*   **Directory (after header):**
    *   Counts: `numTimesteps * 4` bytes (`uint32` LE) [S1, unofficial].
    *   Offsets: `numTimesteps * 4` bytes (`uint32` LE) [S1, unofficial].
*   **Gaussian Record (32 bytes):**
    *   Bytes 0-11: Position (`float32[3]` LE) [S1, unofficial].
    *   Bytes 12-23: Scale (`float32[3]` LE) [S1, unofficial].
    *   Bytes 24-27: Color (`uint8[4]`, normalized by dividing by 255) [S1, unofficial].
    *   Bytes 28-31: Rotation (`int8[4]`, normalized by dividing by 127) [S1, unofficial].

**Parameters:**
*   `TEX_WIDTH`: 4096. Width of the data texture, must match the shader [S1, unofficial].
*   `HEADER_SIZE`: 44 bytes [S1, unofficial].
*   `HEAD_PROBE`: `HEADER_SIZE + 8192` (8236 bytes). Size of the initial HTTP Range request to probe the header and directory [S1, unofficial].

**Steps:**
1.  **Probe Header and Directory:** Fetch bytes `0` to `HEAD_PROBE - 1` using an HTTP Range request [S1, unofficial]. If the server returns `206 Partial Content`, parse the directory from the probe buffer to extract `numTimesteps`, counts, and offsets [S1, unofficial]. If the server returns `200 OK` (ignoring the Range request), the entire file has been downloaded; parse the full buffer as a complete file and return [S1, unofficial].
2.  **Parse Timestep 0:** Determine if the first timestep block is fully contained within the probe buffer by checking if `blockEnd(0) <= probeBuf.byteLength` [S1, unofficial]. If contained, use the probe buffer directly [S1, unofficial]. If not, fetch the specific byte range for timestep 0 using `fetchRange` [S1, unofficial]. Call `parseTimestep` on the data and emit `onTimestep(0, ...)` [S1, unofficial].
3.  **Stream Remaining Timesteps:** Fetch bytes from `m.offsets[1]` to `total - 1` in a single HTTP Range request [S1, unofficial]. Allocate a `Uint8Array` of size `total - m.offsets[1]` [S1, unofficial]. Read chunks from the response body into this array [S1, unofficial]. After each chunk, call `flush()`: iterate through `nextT` starting at 1, check if `blockEnd(nextT) - restStart <= received`, and if true, call `parseTimestep` and `onTimestep`, then increment `nextT` [S1, unofficial].

**Formulas:**
*   **Center Calculation from Bounding Box:**
    $$center_x = \frac{bbox_{min,x} + bbox_{max,x}}{2}$$
    $$center_y = \frac{bbox_{min,y} + bbox_{max,y}}{2}$$
    $$center_z = \frac{bbox_{min,z} + bbox_{max,z}}{2}$$
    $$radius = 0.5 \times \sqrt{(bbox_{max,x} - bbox_{min,x})^2 + (bbox_{max,y} - bbox_{min,y})^2 + (bbox_{max,z} - bbox_{min,z})^2}$$
    If radius is 0, use 1 [S1, unofficial].
*   **Rotation Normalization:**
    $$q_i = \frac{v_i}{127}$$
    where $v_i$ is the signed int8 value from the file [S1, unofficial].
*   **Color Normalization:**
    $$c_i = \frac{u_i}{255}$$
    where $u_i$ is the unsigned uint8 value from the file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def http_get_range(url, start, end):
    """Simulates an HTTP GET with Range: bytes=start-end header.
    Returns a dict with 'status' (int) and 'body' (bytes)."""
    # Replace with actual HTTP client implementation (e.g., urllib, requests)
    raise NotImplementedError("Replace with actual HTTP client call")

def parse_header(data):
    magic = data[0:4]
    if magic != b'4DGS':
        raise ValueError("Invalid magic header")
    version = struct.unpack_from('<I', data, 4)[0]
    num_timesteps = struct.unpack_from('<I', data, 8)[0]
    fps = struct.unpack_from('<f', data, 16)[0]
    bbox = struct.unpack_from('<ffffff', data, 20)
    return {'version': version, 'numTimesteps': num_timesteps, 'fps': fps, 'bbox': bbox}

def parse_directory(data, num_timesteps):
    # Directory layout: counts (numTimesteps * 4 bytes), then offsets (numTimesteps * 4 bytes)
    counts = struct.unpack_from('<' + 'I' * num_timesteps, data, 0)
    offsets = struct.unpack_from('<' + 'I' * num_timesteps, data, num_timesteps * 4)
    return {'counts': counts, 'offsets': offsets}

def parse_timestep(data, bbox):
    gaussians = []
    stride = 32
    num_gaussians = len(data) // stride
    for i in range(num_gaussians):
        offset = i * stride
        pos = struct.unpack_from('<fff', data, offset)
        scale = struct.unpack_from('<fff', data, offset + 12)
        color_u8 = struct.unpack_from('<BBBB', data, offset + 24)
        rot_i8 = struct.unpack_from('<iiii', data, offset + 28)
        color = [c / 255.0 for c in color_u8]
        rot = [r / 127.0 for r in rot_i8]
        gaussians.append({'pos': pos, 'scale': scale, 'color': color, 'rot': rot})
    return gaussians

def load_4dgs_v1_progressive(url, on_timestep):
    HEADER_SIZE = 44
    HEAD_PROBE_SIZE = HEADER_SIZE + 8192

    # Step 1: Probe
    probe_resp = http_get_range(url, 0, HEAD_PROBE_SIZE - 1)
    if probe_resp.status != 206:
        # Server ignored Range request, full file downloaded
        header = parse_header(probe_resp.body[:HEADER_SIZE])
        directory = parse_directory(probe_resp.body[HEADER_SIZE:], header['numTimesteps'])
        for t in range(header['numTimesteps']):
            start = directory['offsets'][t]
            count = directory['counts'][t]
            data = probe_resp.body[start:start + count]
            gaussians = parse_timestep(data, header['bbox'])
            on_timestep(t, gaussians)
        return

    # Parse header and directory from probe
    header = parse_header(probe_resp.body[:HEADER_SIZE])
    directory = parse_directory(probe_resp.body[HEADER_SIZE:], header['numTimesteps'])
    num_timesteps = header['numTimesteps']
    offsets = directory['offsets']
    counts = directory['counts']

    # Step 2: Parse Timestep 0
    t0_end = offsets[0] + counts[0]
    if t0_end <= len(probe_resp.body):
        t0_data = probe_resp.body[offsets[0]:t0_end]
    else:
        t0_resp = http_get_range(url, offsets[0], offsets[0] + counts[0] - 1)
        t0_data = t0_resp.body
    gaussians_t0 = parse_timestep(t0_data, header['bbox'])
    on_timestep(0, gaussians_t0)

    # Step 3: Stream remaining timesteps
    if num_timesteps > 1:
        rest_start = offsets[1]
        total_size = offsets[-1] + counts[-1]
        remaining_resp = http_get_range(url, rest_start, total_size - 1)
        remaining_buf = bytearray(total_size - rest_start)
        next_t = 1
        received = 0

        # Simulate chunked response handling
        for chunk in remaining_resp.chunks:
            remaining_buf[received:received + len(chunk)] = chunk
            received += len(chunk)
            while next_t < num_timesteps:
                block_end = offsets[next_t] + counts[next_t]
                if block_end - rest_start <= received:
                    t_data = remaining_buf[offsets[next_t] - rest_start:block_end - rest_start]
                    gaussians = parse_timestep(t_data, header['bbox'])
                    on_timestep(next_t, gaussians)
                    next_t += 1
                else:
                    break
```

## Subtopics

### [4DGS v2 Spacetime Loader](23028-4dgs-v2-spacetime-loader.md)
The 4DGS v2 Spacetime Loader parses `.4dsplat` v2 files by separating a scene into a static persistent canvas and dynamic temporal tracks defined by control points and position trajectories. It sets itself apart by storing one static gaussian set plus dynamic trajectories, allowing the viewer to paint the static canvas as bytes arrive and interpolate dynamic tracks continuously on the GPU after the stream completes. Choose it for camera-aware "Motion" clips where the subject moves within a fixed camera frame, as it prevents file size from scaling with clip length for non-moving elements and avoids per-timestep texture re-uploads.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of timesteps and gaussians per timestep [G].
*   **Memory Complexity:** Proportional to the size of the currently loaded timestep block; the streaming approach avoids loading all timesteps into memory simultaneously [G].
*   **Performance:** Parsing is fast, but texture uploads occur per timestep change [S1, unofficial]. Performance depends on network latency and server support for Range requests; if the server ignores Range requests, the entire file is downloaded, increasing initial load time significantly [S1, unofficial].
*   **Strengths:** Simple implementation, works with standard HTTP servers, allows immediate rendering of the first timestep [S1, unofficial].
*   **Limitations:** Inefficient for scrubbing through time as it requires re-uploading textures for each timestep; file size scales with clip length [S1, unofficial].
*   **When to use:** Legacy `.4dsplat` v1 files, or when the viewer does not support the v2 spacetime format [S1, unofficial].
*   **When not to use:** For long clips where file size and continuous interpolation are critical; use [4DGS v2 Spacetime Loader](23028-4dgs-v2-spacetime-loader.md) instead [S1, unofficial].

## Background
The method was developed to support the initial `.4dsplat` v1 format, which stores independent Gaussian blocks per timestep [S1, unofficial]. It is implemented in the `web/components/Splat/loader.ts` file of the `devarshh/volumetric-video-4dgs` repository [S1, unofficial].

## Sources
[S1] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
