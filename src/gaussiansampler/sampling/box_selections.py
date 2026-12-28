"""On-disk Gaussian selections and per-frame box annotations."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_BOX_NUMBER = 2_147_483_647


class SelectionFile:
    def __init__(self, ply_path, gaussian_count):
        self.path = ply_path.with_suffix(ply_path.suffix + ".selections.json")
        self.gaussian_count = gaussian_count
        digest = hashlib.sha256()
        with ply_path.open("rb") as ply:
            for chunk in iter(lambda: ply.read(1024 * 1024), b""):
                digest.update(chunk)
        self.ply_digest = digest.hexdigest()

    def read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return self.parse(data)

    def parse(self, data):
        if not isinstance(data, dict) or data.get("ply_sha256") != self.ply_digest:
            raise ValueError(f"{self.path.name} does not match the loaded PLY")
        raw_boxes = data.get("boxes", {"1": data.get("selected_ids")})
        if not isinstance(raw_boxes, dict):
            raise TypeError(f"{self.path.name} contains invalid boxes")

        boxes = {}
        assigned = set()
        for key, ids in raw_boxes.items():
            number = int(key)
            if str(number) != key or not 1 <= number <= MAX_BOX_NUMBER:
                raise ValueError(
                    f"{self.path.name} contains invalid box number {key!r}"
                )
            if not isinstance(ids, list) or any(
                type(index) is not int or not 0 <= index < self.gaussian_count
                for index in ids
            ):
                raise ValueError(f"{self.path.name} contains invalid Gaussian IDs")
            if assigned.intersection(ids):
                raise ValueError(
                    f"{self.path.name} assigns a Gaussian to multiple boxes"
                )
            if ids:
                boxes[number] = tuple(sorted(set(ids)))
                assigned.update(ids)
        return boxes

    def payload(self, boxes):
        return {"ply_sha256": self.ply_digest, "boxes": dict(sorted(boxes.items()))}

    def write(self, boxes):
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as file:
                temporary_path = Path(file.name)
                json.dump(self.payload(boxes), file, indent=2)
                file.write("\n")
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def frame_box_metadata(boxes):
    coordinates = {
        number: dict(zip(("x_min", "y_min", "x_max", "y_max"), bounds))
        for number, bounds in sorted(boxes.items())
    }
    return {
        "box": next(iter(coordinates.values())) if len(coordinates) == 1 else None,
        "boxes": [
            {"index": number, **bounds} for number, bounds in coordinates.items()
        ],
    }
