import argparse
import io
import json
import logging
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import numpy as np
from PIL import Image

from gaussiansampler.sampling.box_selections import SelectionFile, frame_box_metadata

LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 16_384
MAX_SELECTION_BYTES = 64 * 1024 * 1024
MAX_DIMENSION = 4096
MAX_PIXELS = 4096 * 2160


def encode_frame(pixels, bounds, *, capture, jpeg):
    with io.BytesIO() as output:
        image = Image.fromarray(pixels)
        if jpeg:
            image.save(output, format="JPEG", quality=85)
        else:
            image.save(output, format="PNG")
        data = output.getvalue()
    if not capture:
        return "image/jpeg" if jpeg else "image/png", data

    with io.BytesIO() as output:
        with ZipFile(output, "w") as archive:
            archive.writestr("frame.jpg" if jpeg else "frame.png", data)
            archive.writestr(
                "frame_box.json", json.dumps(frame_box_metadata(bounds)) + "\n"
            )
        return "application/zip", output.getvalue()


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def camera_matrix(request, name, size):
    rows = request.get(name)
    if (
        not isinstance(rows, list)
        or len(rows) != size
        or any(
            not isinstance(row, list)
            or len(row) != size
            or any(type(value) not in (int, float) for value in row)
            for row in rows
        )
    ):
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"{name} must be a {size}x{size} number matrix"
        )

    try:
        with np.errstate(over="ignore"):
            matrix = np.asarray(rows, dtype=np.float32)
    except OverflowError as error:
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"{name} contains out-of-range values"
        ) from error
    if not np.isfinite(matrix).all():
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{name} must contain finite values")
    return matrix


class Scene:
    def __init__(self, root, idle_seconds):
        self.root = root
        self.idle_seconds = idle_seconds
        self.name = None
        self.renderer = None
        self.kind = None
        self.selections = None
        self.box_cache = None
        self.last_render = 0.0

    def unload(self):
        if self.renderer is None:
            return

        import torch

        LOGGER.info("Unloading %s", self.name)
        self.renderer = None
        self.name = None
        self.kind = None
        self.selections = None
        self.box_cache = None
        torch.cuda.empty_cache()

    def expire(self):
        if (
            self.renderer is not None
            and time.monotonic() - self.last_render >= self.idle_seconds
        ):
            self.unload()

    def scene_path(self, name):
        if (
            not isinstance(name, str)
            or name in {"", ".", ".."}
            or any(character in name for character in ("/", "\\", "\x00"))
        ):
            raise RequestError(HTTPStatus.BAD_REQUEST, "Expected a scene folder name")
        try:
            folder = (self.root / name).resolve()
            path = folder / "splat.ply"
            exists = (
                folder.is_relative_to(self.root)
                and folder != self.root
                and path.resolve().is_relative_to(folder)
                and path.is_file()
            )
        except (OSError, RuntimeError, ValueError):
            exists = False
        if not exists:
            raise RequestError(HTTPStatus.NOT_FOUND, "Scene not found")
        return path

    def load(self, name, kind="splat"):
        if kind not in ("splat", "water", "box"):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "Expected renderer splat, water, or box"
            )
        if name == self.name and kind == self.kind and self.renderer is not None:
            return
        path = self.scene_path(name)

        if kind == "water":
            from gaussiansampler.sampling.water_gsplat_renderer import (
                WaterGsplatRenderer,
            )

            factory = WaterGsplatRenderer
        elif kind == "box":
            from gaussiansampler.sampling.tracked_water_renderer import (
                TrackedWaterRenderer,
            )

            factory = TrackedWaterRenderer
        else:
            from gaussiansampler.sampling.gsplat_renderer import GsplatRenderer

            factory = GsplatRenderer

        # Free the previous scene before allocating GPU memory for the new one.
        self.unload()
        LOGGER.info("Loading %s with renderer %s", name, kind)
        renderer = factory(str(path))
        if kind == "box":
            self.selections = SelectionFile(path, len(renderer.colors))
        self.renderer = renderer
        self.kind = kind
        self.name = name
        self.last_render = time.monotonic()

    def view(self):
        c2w, center, radius = self.renderer.get_centered_c2w()
        return {
            "c2w": c2w.tolist(),
            "center": center.tolist(),
            "radius": radius,
            "has_water": getattr(self.renderer, "water_renderer", None) is not None,
            "cameras": np.asarray(
                getattr(self.renderer, "dataset_cameras", [])
            ).tolist(),
        }

    def download_boxes(self, name):
        ply = self.scene_path(name)
        path = ply.with_suffix(ply.suffix + ".selections.json")
        try:
            return path.read_bytes()
        except FileNotFoundError as error:
            raise RequestError(
                HTTPStatus.NOT_FOUND, "No saved selections for this scene"
            ) from error

    def require_scene(self, name):
        if self.renderer is None or name != self.name:
            raise RequestError(HTTPStatus.CONFLICT, "Requested scene is not loaded")

    def require_selections(self, name):
        self.require_scene(name)
        if self.selections is None:
            raise RequestError(
                HTTPStatus.CONFLICT, "Load the scene with the box renderer"
            )
        return self.selections

    def read_boxes(self, name):
        selections = self.require_selections(name)
        try:
            stat = selections.path.stat()
            revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        except FileNotFoundError:
            revision = None
        if self.box_cache is not None and revision == self.box_cache[0]:
            return self.box_cache[1]
        try:
            boxes = selections.read()
        except (TypeError, ValueError) as error:
            raise RequestError(HTTPStatus.CONFLICT, str(error)) from error
        self.box_cache = (revision, boxes)
        return boxes

    def save_boxes(self, name, request):
        selections = self.require_selections(name)
        if request.get("ply_sha256") != selections.ply_digest:
            raise RequestError(
                HTTPStatus.CONFLICT, "Selections do not match the loaded PLY"
            )
        try:
            boxes = selections.parse(request)
        except (TypeError, ValueError) as error:
            raise RequestError(HTTPStatus.BAD_REQUEST, str(error)) from error
        selections.write(boxes)
        self.box_cache = None
        return selections.payload(boxes)

    def render(self, request, *, capture=False):
        name = request.get("scene")
        self.require_scene(name)
        if request.get("renderer", self.kind) != self.kind:
            raise RequestError(HTTPStatus.CONFLICT, "Requested renderer is not loaded")
        has_water = getattr(self.renderer, "water_renderer", None) is not None
        mode = request.get("mode", "underwater" if has_water else "splat")
        if mode not in ("splat", "water", "underwater"):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "Expected mode splat, water, or underwater"
            )
        if mode != "splat" and not has_water:
            raise RequestError(
                HTTPStatus.CONFLICT, "The loaded renderer has no water medium"
            )
        boxes = self.read_boxes(name) if capture else {}

        width, height = request.get("width"), request.get("height")
        if (
            type(width) is not int
            or type(height) is not int
            or not 1 <= width <= MAX_DIMENSION
            or not 1 <= height <= MAX_DIMENSION
            or width * height > MAX_PIXELS
        ):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                f"Expected positive integer dimensions up to {MAX_DIMENSION} per side "
                f"and {MAX_PIXELS} total pixels",
            )
        c2w = camera_matrix(request, "c2w", 4)
        intrinsics = camera_matrix(request, "K", 3)
        if np.linalg.slogdet(c2w)[0] == 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "c2w must be invertible")
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "K must have positive focal lengths"
            )
        background = request.get("background", (1.0, 0.0, 1.0))
        if (
            not isinstance(background, (list, tuple))
            or len(background) != 3
            or any(
                type(value) not in (int, float) or not 0 <= value <= 1
                for value in background
            )
        ):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "Expected three background values from 0 to 1"
            )

        import torch

        render = self.renderer.render
        if mode == "water":
            render = self.renderer.render_medium
        elif mode == "underwater":
            render = self.renderer.render_underwater

        bounds = {}
        try:
            with torch.no_grad():
                image = render(c2w, intrinsics, width, height, bg_color=background)
                pixels = (image.cpu().numpy() * 255).astype(np.uint8)
                if mode != "water" and boxes:
                    projection = self.renderer.projection
                    for number, selection in boxes.items():
                        indices = torch.as_tensor(
                            selection, device=projection.centers.device
                        )
                        box = projection.bounding_box(indices)
                        if box is not None:
                            bounds[number] = box
        finally:
            if self.kind == "box":
                self.renderer.projection = None
        self.last_render = time.monotonic()
        return pixels, bounds


class RenderServer(ThreadingHTTPServer):
    def __init__(self, address, scene):
        self.scene = scene
        self.scene_lock = Lock()
        super().__init__(address, RenderHandler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address

    def service_actions(self):
        if self.scene_lock.acquire(blocking=False):
            try:
                self.scene.expire()
            finally:
                self.scene_lock.release()


class RenderHandler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if code != HTTPStatus.TOO_MANY_REQUESTS and not (
            code == HTTPStatus.OK and getattr(self, "is_preview", False)
        ):
            super().log_request(code, size)

    def do_GET(self):
        self.handle_api("GET")

    def do_POST(self):
        self.handle_api("POST")

    def do_PUT(self):
        self.handle_api("PUT")

    def handle_api(self, method):
        try:
            status, content_type, body = self.dispatch(method, urlsplit(self.path))
        except RequestError as error:
            status, content_type, body = self.json_response(
                error.status, {"error": str(error)}
            )
        except Exception:
            LOGGER.exception("Request failed")
            status, content_type, body = self.json_response(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Request failed. See server logs."},
            )
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            LOGGER.info("Client disconnected before receiving the response")

    def dispatch(self, method, target):
        path = target.path
        payload = {}
        frame_request = method == "POST" and path in ("/render", "/capture")
        if method == "POST" and path in ("/load", "/render", "/capture"):
            payload = self.read_json()
        elif method == "PUT" and path == "/boxes":
            payload = self.read_json(MAX_SELECTION_BYTES)
        self.is_preview = frame_request and payload.get("preview") is True
        lock = self.server.scene_lock
        if not lock.acquire(blocking=not self.is_preview):
            raise RequestError(
                HTTPStatus.TOO_MANY_REQUESTS, "Renderer busy; preview dropped"
            )
        try:
            if not frame_request:
                return self.dispatch_scene(method, target, payload)
            scene = self.server.scene
            scene.expire()
            pixels, bounds = scene.render(payload, capture=path == "/capture")
        finally:
            lock.release()

        content_type, body = encode_frame(
            pixels,
            bounds,
            capture=path == "/capture",
            jpeg=self.is_preview and payload.get("preview_format") == "jpeg",
        )
        return HTTPStatus.OK, content_type, body

    def dispatch_scene(self, method, target, payload):
        scene = self.server.scene
        scene.expire()
        path = target.path
        if method == "GET" and path == "/status":
            return self.json_response(
                HTTPStatus.OK, {"scene": scene.name, "renderer": scene.kind}
            )
        if method == "POST" and path == "/load":
            scene.load(payload.get("scene"), payload.get("renderer", "splat"))
            result = {"scene": scene.name}
            if payload.get("view") is True:
                result["view"] = scene.view()
            return self.json_response(HTTPStatus.OK, result)
        if path in ("/boxes", "/selections"):
            names = parse_qs(target.query).get("scene", [])
            if len(names) != 1:
                raise RequestError(
                    HTTPStatus.BAD_REQUEST, "Expected one scene query parameter"
                )
            if method == "GET" and path == "/selections":
                return HTTPStatus.OK, "application/json", scene.download_boxes(names[0])
            if method == "GET" and path == "/boxes":
                boxes = scene.read_boxes(names[0])
                return self.json_response(
                    HTTPStatus.OK, scene.selections.payload(boxes)
                )
            if method == "PUT" and path == "/boxes":
                boxes = scene.save_boxes(names[0], payload)
                return self.json_response(HTTPStatus.OK, boxes)
        raise RequestError(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def read_json(self, limit=MAX_REQUEST_BYTES):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Expected application/json"
            )
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "Invalid Content-Length"
            ) from error
        if size > limit:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "JSON body is too large"
            )
        if size <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Expected a JSON body")
        try:
            request = json.loads(self.rfile.read(size))
        except TimeoutError as error:
            raise RequestError(
                HTTPStatus.REQUEST_TIMEOUT, "Timed out reading the body"
            ) from error
        except (ValueError, RecursionError) as error:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid JSON") from error
        if not isinstance(request, dict):
            raise RequestError(HTTPStatus.BAD_REQUEST, "Expected a JSON object")
        return request

    @staticmethod
    def json_response(status, payload):
        return status, "application/json", json.dumps(payload).encode()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Serve Gaussian splat renders over HTTP."
    )
    parser.add_argument(
        "scene_root", type=Path, help="Directory containing NAME/splat.ply scenes."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)."
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="HTTP port (default: 8765)."
    )
    parser.add_argument(
        "--idle-seconds", type=int, default=1200, help="Idle timeout (default: 1200)."
    )
    args = parser.parse_args(argv)
    if not args.scene_root.is_dir():
        parser.error("scene_root must be a directory")
    if args.idle_seconds <= 0:
        parser.error("--idle-seconds must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    scene = Scene(args.scene_root.resolve(), args.idle_seconds)
    with RenderServer((args.host, args.port), scene) as server:
        LOGGER.info("Listening on %s:%s", *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with server.scene_lock:
                scene.unload()


if __name__ == "__main__":
    main()
