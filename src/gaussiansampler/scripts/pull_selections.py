"""Download the desktop recorder's selection file from a named remote scene."""

import argparse
from pathlib import Path
from urllib.parse import urlencode

from gaussiansampler.sampling.remote_renderer import RemoteError, RendererClient


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download saved Gaussian selections.")
    parser.add_argument("scene", help="Scene folder name on the renderer host.")
    parser.add_argument(
        "--remote", required=True, metavar="URL", help="Renderer base URL."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file (default: splats/SCENE/splat.ply.selections.json).",
    )
    args = parser.parse_args(argv)
    if args.scene in ("", ".", "..") or any(
        char in args.scene for char in ("/", "\\", "\x00")
    ):
        parser.error("Expected a scene folder name")

    output = args.output or Path("splats", args.scene, "splat.ply.selections.json")
    try:
        client = RendererClient(args.remote)
        query = urlencode({"scene": args.scene})
        data = client.request(f"/selections?{query}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as file:
            file.write(data)
    except FileExistsError:
        parser.exit(1, f"{output} already exists. Choose another output path.\n")
    except (OSError, RemoteError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(output)


if __name__ == "__main__":
    main()
