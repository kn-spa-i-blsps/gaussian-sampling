"""HTTP client for the recorder and selection downloader."""

import io
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

MAX_PREVIEW_IN_FLIGHT = 64


class RemoteError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class PreviewPacer:
    """Keep enough previews in flight to cover their measured response time."""

    def __init__(self, fps):
        self.target = self.fps = fps
        self.next_request = float("-inf")
        self.last_busy = float("-inf")
        self.last_increase = float("-inf")
        self.feedback_until = None
        self.delivered = 0
        self.dropped = 0
        self.response_time = None
        self.response_variation = 0.0

    def observe_response(self, elapsed):
        self.delivered += 1
        if self.response_time is None:
            self.response_time = elapsed
            return
        error = elapsed - self.response_time
        self.response_time += error * 0.125
        self.response_variation += (abs(error) - self.response_variation) * 0.25

    @property
    def in_flight_limit(self):
        if self.response_time is None:
            return 1
        response_budget = self.response_time + 2 * self.response_variation
        return min(MAX_PREVIEW_IN_FLIGHT, max(1, math.ceil(response_budget * self.fps)))

    def set_target(self, fps):
        if self.fps == self.target:
            self.fps = fps
        else:
            self.fps = min(self.fps, fps)
        self.target = fps

    def ready(self, now, pending):
        if self.feedback_until is None:
            self.feedback_until = now + 0.5
        elif now >= self.feedback_until:
            responses = self.delivered + self.dropped
            if self.dropped >= 2 and self.dropped / responses >= 0.12:
                loss = self.dropped / responses
                self.fps = max(min(1, self.target), self.fps * (1 - 0.25 * loss))
                self.last_busy = now
            self.delivered = self.dropped = 0
            self.feedback_until = now + 0.5
        if now - max(self.last_busy, self.last_increase) >= 1:
            self.fps = min(self.target, self.fps + max(1, self.target * 0.1))
            self.last_increase = now
        return now >= self.next_request and pending < self.in_flight_limit

    def sent(self, now):
        interval = 1 / self.fps
        scheduled = (
            self.next_request if now - self.next_request <= interval / 2 else now
        )
        self.next_request = scheduled + interval

    def busy(self):
        self.dropped += 1


class RendererClient:
    def __init__(self, url):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.query
            or parsed.fragment
        ):
            raise RemoteError("Expected an HTTP or HTTPS renderer URL")
        self.url = url.rstrip("/")

    def request(self, path, payload=None, *, timeout=120):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        try:
            with urlopen(
                Request(self.url + path, body, headers), timeout=timeout
            ) as response:
                return response.read()
        except HTTPError as error:
            with error:
                try:
                    message = json.load(error).get("error") or error.reason
                except (ValueError, AttributeError):
                    message = error.reason
            raise RemoteError(
                f"Renderer HTTP {error.code}: {message}", error.code
            ) from error
        except (URLError, OSError, ValueError) as error:
            raise RemoteError(f"Could not reach renderer: {error}") from error

    def request_json(self, path, payload=None):
        try:
            return json.loads(self.request(path, payload))
        except ValueError as error:
            raise RemoteError("Renderer returned invalid JSON") from error


class RemoteRenderer:
    def __init__(self, url, scene, kind):
        self.client = RendererClient(url)
        self.scene = scene
        self.kind = kind
        result = self._load(view=True)
        try:
            view = result["view"]
            self.c2w = np.asarray(view["c2w"], dtype=np.float32)
            self.center = np.asarray(view["center"], dtype=np.float32)
            self.radius = float(view["radius"])
            self.dataset_cameras = np.asarray(view["cameras"], dtype=np.float32)
            self.has_water = bool(view["has_water"])
            if self.c2w.shape != (4, 4) or self.center.shape != (3,):
                raise ValueError("Invalid camera shape")
        except (KeyError, TypeError, ValueError) as error:
            raise RemoteError(
                "Renderer returned invalid scene view metadata"
            ) from error

    def _load(self, *, view=False):
        return self.client.request_json(
            "/load", {"scene": self.scene, "renderer": self.kind, "view": view}
        )

    def get_centered_c2w(self):
        return self.c2w, self.center, self.radius

    def render_frame(self, request):
        mode = ("splat", "water", "underwater")[request["context"].render_mode]
        payload = {
            "scene": self.scene,
            "renderer": self.kind,
            "mode": mode,
            "width": request["width"],
            "height": request["height"],
            "c2w": request["c2w"].tolist(),
            "K": request["K"].tolist(),
            "background": (np.asarray(request["background_color"]) / 255).tolist(),
            "preview": request["output_path"] is None,
            "preview_format": "jpeg",
        }
        endpoint = "/capture" if self.kind == "box" else "/render"
        timeout = 10 if payload["preview"] else 120
        try:
            data = self.client.request(endpoint, payload, timeout=timeout)
        except RemoteError as error:
            if (
                error.status != 409
                or self.client.request_json("/status")["scene"] is not None
            ):
                raise
            self._load()
            data = self.client.request(endpoint, payload, timeout=timeout)

        metadata = None
        try:
            if self.kind == "box":
                with ZipFile(io.BytesIO(data)) as archive:
                    metadata = json.loads(archive.read("frame_box.json"))
                    filename = (
                        "frame.jpg"
                        if "frame.jpg" in archive.namelist()
                        else "frame.png"
                    )
                    data = archive.read(filename)
            with Image.open(io.BytesIO(data)) as image:
                return np.asarray(image.convert("RGB")), metadata
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            raise RemoteError("Renderer returned an invalid frame") from error
