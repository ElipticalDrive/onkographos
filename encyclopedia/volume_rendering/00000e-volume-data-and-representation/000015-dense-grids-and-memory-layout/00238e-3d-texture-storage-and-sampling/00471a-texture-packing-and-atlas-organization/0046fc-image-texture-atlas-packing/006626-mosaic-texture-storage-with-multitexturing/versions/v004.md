# Mosaic Texture Storage with Multitexturing

    Also called: Mosaic configuration, RGBA channel splitting

    ## Overview
    Mosaic Texture Storage with Multitexturing is a technique to store 3D volumetric data (slices) in 2D textures by treating the RGBA channels of a 2D texture as four independent single-channel textures, and using multiple texture units (multitexturing) to store additional slices, thereby maximizing GPU texture capacity on platforms lacking 3D texture support [S1]. Unlike standard 3D textures which are optional in OpenGL ES 2.0 and unsupported by most mobile devices, this method uses mandatory 2D textures and multitexturing to achieve larger storage capacity than standard 2D mosaic configurations which do not exploit all channels or texture units [S1].

    ## How it works
    **Inputs:** A 3D volume consisting of $N$ slices [S1].
    **Outputs:** A set of 2D texture objects bound to available texture units [S1].

    **Data Structures:**
    *   **Texture Unit:** A GPU resource capable of holding one 2D texture [G].
    *   **2D Texture:** An image of width $W$ and height $H$ with 4 color channels (Red, Green, Blue, Alpha) [S1]. Each channel stores a sequence of volume slices side-by-side [S1].
    *   **Slice:** A 2D image of size $S_{width} \times S_{height}$ representing one depth layer of the volume [S1].

    **Parameters:**
    *   $C_{units}$: Number of available texture units. Typical value: 8 [S1].
    *   $C_{channels}$: Number of color channels per texture. Value: 4 (RGBA) [S1].
    *   $W, H$: Dimensions of the 2D texture in texels. Typical value: $2048 \times 2048$ [S1].
    *   $S_{width}, S_{height}$: Dimensions of a single volume slice. Assumed to match $W, H$ for direct mapping [S1].

    **Algorithm:**
    The method packs volume slices into the texture channels in a specific order: Red, Green, Blue, Alpha, then moving to the next texture unit [S1].
    1. Initialize a global slice index $i = 0$ [G].
    2. Iterate through available texture units $u$ from $0$ to $C_{units} - 1$ [G].
    3. For each unit $u$, iterate through channels $c$ in order: Red ($0$), Green ($1$), Blue ($2$), Alpha ($3$) [S1].
    4. For each channel $c$, fill it with consecutive slices starting from index $i$:
        *   Calculate the number of slices that fit in one channel: $N_{chan} = \min(N - i, \lfloor W / S_{width} \rfloor)$ [G].
        *   The capacity of a channel is determined by the texture width $W$ if slices are packed side-by-side along the X-axis [S1].
        *   For $k$ from $0$ to $N_{chan} - 1$:
            *   Bind the current 2D texture to unit $u$ [G].
            *   Write slice $i+k$ into the channel $c$ at horizontal offset $k \times S_{width}$ [S1].
            *   Increment $i$ [G].
        *   If $i \ge N$, stop [G].
    5. If all texture units and channels are exhausted and $i < N$, the volume exceeds device capacity [S1].

    **Pseudocode:**
    ```python
    def allocate_texture(w, h):
        """Returns a 2D texture represented as a list of 4 channels (RGBA), each a 2D array of size h x w [G]."""
        return [[[0] * w for _ in range(h)] for _ in range(4)] [G]

    def copy_slice_to_channel(texture, channel_idx, slice_data, x, y):
        """Copies slice_data (h x w array) into texture[channel_idx] at offset (x, y) [G]."""
        h, w = len(slice_data), len(slice_data[0]) [G]
        for dy in range(h):
            for dx in range(w):
                texture[channel_idx][y + dy][x + dx] = slice_data[dy][dx] [G]

    def pack_volume_to_multitexture(volume_slices, max_texture_units=8, texture_width=2048, texture_height=2048, slice_width=2048, slice_height=2048):
        num_slices = len(volume_slices)
        if num_slices == 0:
            return []

        channels = [0, 1, 2, 3]  # R, G, B, A
        textures = []

        for _ in range(max_texture_units):
            textures.append(allocate_texture(texture_width, texture_height)) [G]

        slice_index = 0

        for u in range(max_texture_units):
            if slice_index >= num_slices:
                break
            for c in channels:
                if slice_index >= num_slices:
                    break
                remaining_slices = num_slices - slice_index
                capacity = texture_width // slice_width  # Slices packed side-by-side along X-axis [G]
                slices_to_pack = min(remaining_slices, capacity)
                for k in range(slices_to_pack):
                    current_slice = volume_slices[slice_index + k]
                    x_offset = k * slice_width
                    y_offset = 0
                    copy_slice_to_channel(textures[u], c, current_slice, x_offset, y_offset) [G]
                slice_index += slices_to_pack

        return textures
    ```

    **Edge Cases and Pitfalls:**
    *   **Capacity Limits:** The maximum volumetric size supported is $512^3$ voxels on typical devices with 8 texture units of $2048^2$ texels [S1]. If the volume exceeds this, the method fails to store the entire dataset [S1].
    *   **Slice Dimensions:** The algorithm assumes slices fit within the texture width [S1].
    *   **Precision:** Standard 2D textures may have lower texel counts than 3D textures, potentially reducing resolution for the same memory footprint [S1].

    ## Operating characteristics
    *   **Time Complexity:** $O(N)$ where $N$ is the number of slices, as each slice is written once [G].
    *   **Memory Complexity:** $O(C_{units} \times W \times H \times 4)$ bytes, where $W, H$ are texture dimensions [S1]. This is fixed by the GPU's maximum texture unit capacity [S1].
    *   **Performance:** Enables visualization of volumes up to $512^3$ voxels on mobile devices and WebGL by circumventing the lack of native 3D texture support, which is considerably larger than previous mobile techniques [S1].
    *   **Strengths:** Maximizes GPU texture capacity by using all channels and units; compatible with mandatory 2D texture support in OpenGL ES 2.0 and WebGL 1.0 [S1].
    *   **Limitations:** Limited by the number of texture units (typically 8) and texture dimensions (typically $2048^2$); does not support native 3D texture filtering or addressing directly [S1].
    *   **When to use:** When rendering large volumetric datasets on mobile devices or WebGL environments that lack 3D texture support [S1].
    *   **When not to use:** When the volume exceeds the packed capacity ($512^3$ on typical hardware) [S1].

    ## Background
    The technique was proposed to address the limitation that mobile devices and WebGL do not support 3D textures [S1]. Standard 2D mosaic configurations store slices in a single 2D texture but do not exploit all channels or texture units, limiting storage capacity [S1]. This method extends the mosaic configuration to exploit the maximum texture capacity of the GPU by using multitexturing and all RGBA channels [S1]. It enables the visualization of high-resolution medical 3D data sets on mobile devices by circumventing the lack of 3D texture support [S1].

    ## Sources
    [S1] High Resolution Medical 3D Data Sets on Mobile Devices and WebGL, https://doi.org/10.2312/localchapterevents/ceig/ceig12/021-029, fetched 2026-10-26

## Sources
[S1] High Resolution Medical 3D Data Sets on Mobile Devices and WebGL, https://doi.org/10.2312/localchapterevents/ceig/ceig12/021-029, fetched 2026-10-26
