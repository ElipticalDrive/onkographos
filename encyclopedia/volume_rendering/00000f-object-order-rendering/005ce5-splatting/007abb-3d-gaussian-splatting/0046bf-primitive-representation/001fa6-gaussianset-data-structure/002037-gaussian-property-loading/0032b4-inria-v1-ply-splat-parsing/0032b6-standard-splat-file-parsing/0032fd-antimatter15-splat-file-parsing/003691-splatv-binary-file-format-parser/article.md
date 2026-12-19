# Splatv Binary File Format Parser

Also called: .splatv format, SplatvLoader

## Overview
The Splatv Binary File Format Parser loads the `.splatv` binary format, which contains a magic header, JSON camera metadata, and binary splat data chunks [S1, unofficial]. It is used in `gsplat.js` to load `.splatv` files into the scene graph [S1, unofficial]. Unlike the [Antimatter15 .splat File Parsing](6902-antimatter15-splat-file-parsing.md) method, which handles flat, headerless arrays of splat records, Splatv includes a structured header and JSON-encoded camera information [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: An `ArrayBuffer` representing a `.splatv` file, along with texture dimensions `texwidth` and `texheight` [S1, unofficial].
- Output: A `Splat` object containing `SplatvData` added to the scene graph, with the scene camera configured using position and rotation extracted from the file [S1, unofficial].

**Data Structures**
The file structure consists of a header followed by repeated chunks [S1, unofficial].
- Header: 8 bytes total.
  - Bytes 0-3: Magic number (`Int32`, value `0x674b`) [S1, unofficial].
  - Bytes 4-7: Chunk data size (`Int32`) [S1, unofficial].
- Chunk:
  - Chunk Type: UTF-8 string indicating the chunk type (e.g., `"chunks"`, `"splat"`) [S1, unofficial].
  - Chunk Data: `Uint8Array` of length equal to the size specified in the header [S1, unofficial].

**Numbered Steps**
1. **Magic Validation**: Read the first 8 bytes as an `Int32Array`. Check that `intView[0]` equals `0x674b`. If it does not match, throw an error `"Invalid splatv file"` [S1, unofficial].
2. **Read 'chunks' Chunk**: Expect the next chunk type to be `"chunks"` with size `intView[1]`. Decode the chunk data as UTF-8 JSON and parse it into an array of splat chunks [S1, unofficial].
3. **Handle Multiple Chunks**: If the parsed array length is greater than 1, log a warning and proceed only with the first element (`splatChunks[0]`) [S1, unofficial].
4. **Extract Camera Metadata**: From the first chunk descriptor, extract the camera position `[x, y, z]` and rotation as a 3x3 matrix [S1, unofficial]. Convert the 3x3 rotation matrix to a quaternion [G]. If the camera object is missing or invalid (i.e., `camera && cameras && cameras.length` is false), skip updating the camera [S1, unofficial]. Otherwise, set the scene camera's position and rotation [S1, unofficial].
5. **Read 'splat' Chunk**: Read the next chunk [S1, unofficial]. Pass its buffer and the `texwidth`/`texheight` parameters to `SplatvData.Deserialize` [S1, unofficial]. Create a `Splat` object from the deserialized data and add it to the scene [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import json

def parse_splatv(buffer: bytes, texwidth: int, texheight: int) -> dict:
    # Step 1: Magic Validation
    int_view = buffer[:8]
    magic = int.from_bytes(int_view[0:4], byteorder='little', signed=True)
    if magic != 0x674b:
        raise ValueError("Invalid splatv file")
    chunk_size = int.from_bytes(int_view[4:8], byteorder='little', signed=True)

    # Step 2: Read 'chunks' chunk
    offset = 8
    chunk_type_bytes = []
    while offset < len(buffer) and buffer[offset] != 0:
        chunk_type_bytes.append(buffer[offset])
        offset += 1
    chunk_type = bytes(chunk_type_bytes).decode('utf-8')
    offset += 1  # Skip null terminator
    data_size = int.from_bytes(buffer[offset:offset+4], byteorder='little', signed=True)
    offset += 4

    if chunk_type == "chunks":
        chunk_data = buffer[offset:offset+data_size]
        json_str = chunk_data.decode('utf-8')
        splat_chunks = json.loads(json_str)

        if len(splat_chunks) > 1:
            print("Splatv file contains more than one chunk, only the first one will be loaded")

        first_chunk = splat_chunks[0]

        # Step 4: Extract Camera Metadata
        camera_pos = None
        camera_rot = None
        if "camera" in first_chunk and first_chunk["camera"]:
            cam = first_chunk["camera"]
            if "position" in cam and "rotation" in cam:
                camera_pos = cam["position"]
                rot_matrix = cam["rotation"]
                # Convert 3x3 rotation matrix to Quaternion [G]
                camera_rot = [0.0, 0.0, 0.0, 1.0]

        # Step 5: Read 'splat' chunk
        # Pass buffer and texwidth, texheight to SplatvData.Deserialize [S1, unofficial]
        splat_data = {"texwidth": texwidth, "texheight": texheight, "raw": buffer}

        return {"camera_pos": camera_pos, "camera_rot": camera_rot, "splat_data": splat_data}
    return {}
```

**Parameters**
- `texwidth`, `texheight`: Required by `SplatvData.Deserialize`. Not given in the sources. [G] Typically derived from the scene configuration or the splat data itself if embedded.

**Edge Cases and Pitfalls**
- **Multiple Chunks**: If the `chunks` JSON array contains more than one element, only the first is loaded [S1, unofficial].
- **Missing Camera Data**: If the `camera` object is missing or invalid in the JSON, the camera position and rotation are not updated [S1, unofficial].
- **Invalid Magic**: The parser strictly checks for `0x674b` and throws an error on mismatch [S1, unofficial].

## Subtopics

### [4DGS v1 Progressive Loader](20182-4dgs-v1-progressive-loader.md)
The 4DGS v1 Progressive Loader is a streaming parser for volumetric splat files (`.4dsplat` v1) that loads independent Gaussian blocks per timestep. It solves the problem of rendering animated 4D Gaussian Splatting scenes in web browsers by allowing the viewer to re-upload textures on every timestep change without downloading the entire file. Unlike the [4DGS v2 Spacetime Loader](23028-4dgs-v2-spacetime-loader.md), which separates static and dynamic data for continuous interpolation, this method treats each timestep as a self-contained block, requiring full texture updates when scrubbing through time.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Bundles camera initialization data with splat primitives, simplifying asset management [G].
- **Limitations**: Requires the entire file to be loaded into memory, which may be problematic for very large scenes compared to streaming parsers [G]. The format is specific to the `gsplat.js` ecosystem and not a standard open format [G].
- **When to use**: When using `gsplat.js` and needing to load a pre-converted `.splatv` file with embedded camera poses [S1, unofficial].
- **When not to use**: For streaming large datasets or when interoperability with other renderers is required [G].

## Background
The Splatv format and its parser are part of the `gsplat.js` library, a JavaScript implementation of 3D Gaussian Splatting for the web [S1, unofficial]. The format was designed to facilitate the loading of Gaussian splat scenes in browser-based environments, bundling the necessary camera initialization data with the splat primitives [G]. It is used within the `gsplat.js` scene graph to initialize scenes from exported `.splatv` files [S1, unofficial].

## Sources
[S1] huggingface/gsplat.js, https://github.com/huggingface/gsplat.js, fetched 2026-10-27 (unofficial)
