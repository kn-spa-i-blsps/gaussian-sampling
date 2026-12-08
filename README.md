# Gaussian Sampling & Water-Splatting Viewer

View Gaussian splats, render new images, and filter them by background color.
The water viewer adds a learned underwater medium.

## Install

Run from the project directory:

```bash
uv venv
uv pip install -e .
```

For the water viewer, also install [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn):

```bash
uv pip install 'setuptools>=72,<=73' wheel ninja
uv pip install --no-build-isolation -e '.[water]'
```

This needs Git, an NVIDIA GPU and driver, a CUDA toolkit with `nvcc` matching
PyTorch's CUDA version, and a C++ compiler. Rebuild tiny-cuda-nn after changing
PyTorch or CUDA.

## Use

Open a splat and record images with a free camera:

```bash
uv run gs-record /path/to/splat.ply
```

Open the water viewer:

```bash
uv run gs-record-water /path/to/scene/splat.ply
```

Put the medium's `.ckpt` file next to the `.ply`. The viewer loads the first
checkpoint it finds. Use **Mode** to switch between the splat, water, and combined
render. Optional camera markers come from `colmap/sparse/0/` next to the splat.

Open the water recorder with Gaussian tracking:

```bash
uv run gs-record-water-track /path/to/scene/splat.ply
```

Enter a number in the **Box** field at the top right to choose the active
brush. Right-click a visible Gaussian to toggle it in the active box, or hold
**F** and move the cursor to paint Gaussians into it. Painting a Gaussian
assigned to another box moves it to the active box. Press **G** to remove the
Gaussian in the active box closest to the cursor, even through terrain.

The recorder saves labeled selections in `splat.ply.selections.json` beside
the PLY. Existing selections load into box 1. Each box has its own color in
the preview, and **L** toggles the glow while keeping the box outlines.

Recorded PNGs and single-frame captures use the scene's original colors and
contain no glow or box. Each `XXX.png` gets an `XXX_box.json` beside it,
including in both output folders when marked frames are enabled. The JSON
contains a `boxes` array with an `index` and inclusive `x_min`, `y_min`,
`x_max`, and `y_max` pixel coordinates for each projected box. Coordinates
are measured from the PNG's top-left corner and clipped to the image. The
legacy `box` field contains coordinates when exactly one box is projected
and is `null` otherwise.
The **Water medium** mode shows the medium alone.

To set defaults for the recorders, copy [recorder.example.conf](recorder.example.conf)
to `recorder.conf` in the directory you run the command from. Edit it to set camera
controls, resolution, recording FPS, and output settings. Command-line options
override these defaults.

Score rendered images by how much background color they contain:

```bash
uv run gs-score /path/to/images
```

The default background color is magenta. Use `--mark_color` to change it.
Run any command with `--help` for options.

See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for attribution and research citations.
