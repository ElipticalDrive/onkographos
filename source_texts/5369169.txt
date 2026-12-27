# 🟩 Voxel Craft — A Minecraft-style Game in the Browser

A small Minecraft-inspired voxel sandbox that runs **entirely in your browser** —
no installs, no plugins. Built with **Three.js** and vanilla JavaScript.

## ▶️ Play it live

👉 **[Click here to play](https://habibullah142.github.io/voxel-craft/)**

## 🎮 Controls

| Key | Action |
|-----|--------|
| **W A S D** | Move |
| **Mouse** | Look around |
| **Space** | Jump |
| **Shift** | Sprint |
| **Left click** | Break block |
| **Right click** | Place block |
| **1–7** / **Mouse wheel** | Select block |
| **V** | Toggle first / third person |
| **Esc** | Release mouse |

## ✨ Features

- ♾️ **Infinite world** — chunks generate and unload as you walk
- 🏞️ **Biomes** — plains, forest, desert, snowy mountains
- 🌳 **Trees**, ⛏️ **ores** (coal / iron / gold / diamond), 🕳️ **caves**
- 🎨 **Pixel textures** via a texture atlas
- ⚡ **Chunk meshing + face culling** for smooth performance
- 🧍 First & third-person camera

## 🛠️ Tech

- [Three.js](https://threejs.org/) (loaded from CDN)
- Vanilla JavaScript, single `index.html`
- Perlin noise terrain + custom voxel meshing
- `make_atlas.py` generates the pixel-texture atlas (Python + Pillow)

## 🚀 Run locally

```bash
# any static server works, e.g.:
python3 -m http.server 8000
# then open http://127.0.0.1:8000
```

## 📜 License

MIT — free to use, learn from, and build on.
