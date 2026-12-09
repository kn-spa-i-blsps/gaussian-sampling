"""Persistent Gaussian selection for the water recorder."""

import hashlib
import json
from colorsys import hsv_to_rgb
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from gaussiansampler.gui.water_recorder import WaterRecorderExtension

_MAX_BOX_NUMBER = 2_147_483_647
_BOX_COLORS = (
    (56, 240, 78),  # Green
    (255, 139, 34),  # Orange
    (80, 146, 255),  # Blue
    (246, 85, 204),  # Magenta
    (45, 223, 229),  # Cyan
    (255, 72, 81),  # Red
    (187, 129, 255),  # Violet
    (238, 241, 249),  # White
    (39, 177, 139),  # Teal
    (220, 164, 129),  # Tan
)


def box_color(number):
    index = number - 1
    if index < len(_BOX_COLORS):
        return _BOX_COLORS[index]
    hue = (index * 0.618033988749895) % 1
    saturation = (0.50, 0.80, 1.0)[index % 3]
    return tuple(round(channel * 255) for channel in hsv_to_rgb(hue, saturation, 1))


def _selection_glow(alpha, origin, frame_size):
    # Leave room for the dilation and blur, clipped at the actual frame edges.
    padding = 16
    x, y = origin
    height, width = alpha.shape
    left, top = max(x - padding, 0), max(y - padding, 0)
    right = min(x + width + padding, frame_size[0])
    bottom = min(y + height + padding, frame_size[1])
    mask = Image.new("L", (right - left, bottom - top))
    mask.paste(Image.fromarray(alpha), (x - left, y - top))
    halo = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(4))
    return (left, top, right, bottom), ImageChops.screen(mask, halo)


class TrackedWaterRecorderExtension(WaterRecorderExtension):
    window_title = "Underwater Gaussian Splat Tracker"
    paint_key = "F"
    deselect_key = "G"
    glow_key = "L"
    control_bindings = (
        ("Right-click", "Toggle a visible Gaussian in the active box"),
        (
            f"Hold {paint_key} + move mouse",
            "Paint visible Gaussians into the active box",
        ),
        (deselect_key, "Deselect the closest Gaussian in the active box"),
        (glow_key, "Toggle selection glow in the preview"),
    )

    def initialize(self, render_widget):
        super().initialize(render_widget)
        ply_path = Path(render_widget.args.splat_path)
        self.selection_path = ply_path.with_suffix(ply_path.suffix + ".selections.json")
        self.displayed_projection = None
        self.glow_enabled = True
        self._selection_preview = None
        self.active_box = 1
        try:
            digest = hashlib.sha256()
            with ply_path.open("rb") as ply:
                for chunk in iter(lambda: ply.read(1024 * 1024), b""):
                    digest.update(chunk)
            self.ply_digest = digest.hexdigest()
            self.boxes = self._load_boxes(len(render_widget.renderer.colors))
        except (OSError, TypeError, ValueError) as error:
            raise SystemExit(f"Could not load Gaussian selections: {error}") from error

    def _load_boxes(self, gaussian_count):
        try:
            data = json.loads(self.selection_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict) or data.get("ply_sha256") != self.ply_digest:
            raise ValueError(f"{self.selection_path} does not match the loaded PLY")
        raw_boxes = data.get("boxes", {"1": data.get("selected_ids")})
        if not isinstance(raw_boxes, dict):
            raise TypeError(f"{self.selection_path} contains invalid boxes")

        boxes = {}
        assigned = set()
        for key, ids in raw_boxes.items():
            number = int(key)
            if str(number) != key or not 1 <= number <= _MAX_BOX_NUMBER:
                raise ValueError(
                    f"{self.selection_path} contains invalid box number {key!r}"
                )
            if not isinstance(ids, list) or any(
                type(index) is not int or not 0 <= index < gaussian_count
                for index in ids
            ):
                raise ValueError(f"{self.selection_path} contains invalid Gaussian IDs")
            if assigned.intersection(ids):
                raise ValueError(
                    f"{self.selection_path} assigns a Gaussian to multiple boxes"
                )
            if ids:
                boxes[number] = tuple(sorted(set(ids)))
                assigned.update(ids)
        return boxes

    def _save_boxes(self, boxes):
        path = self.selection_path
        data = {"ply_sha256": self.ply_digest, "boxes": dict(sorted(boxes.items()))}
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as file:
                temporary_path = Path(file.name)
                json.dump(data, file, indent=2)
                file.write("\n")
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def render(self, render_widget, c2w, bg_color):
        renderer = render_widget.renderer
        image = super().render(render_widget, c2w, bg_color)
        if hasattr(render_widget, "projection"):
            return image

        # The preview and both saved versions share the first pass's boxes.
        projection = None if render_widget.render_mode == 1 else renderer.projection
        render_widget.projection = projection
        render_widget.selection_boxes = {}
        render_widget.selection_glows = {}
        boxes = self.boxes
        if not boxes:
            self._selection_preview = None
        if projection is None or not boxes:
            return image

        glow_enabled = self.glow_enabled
        size = (projection.width, projection.height)
        view = (c2w.tobytes(), render_widget.K.tobytes(), size, glow_enabled)
        cached = self._selection_preview
        if cached is not None and cached[0] is boxes and cached[1] == view:
            _, _, render_widget.selection_boxes, render_widget.selection_glows = cached
            return image

        for number, selection in sorted(boxes.items()):
            indices = torch.as_tensor(selection, device=projection.centers.device)
            bounds = projection.bounding_box(indices)
            if bounds is None:
                continue
            render_widget.selection_boxes[number] = bounds
            if glow_enabled:
                alpha, origin = projection.render_selection_mask(indices, bounds)
                render_widget.selection_glows[number] = _selection_glow(
                    alpha, origin, size
                )
        self._selection_preview = (
            boxes,
            view,
            render_widget.selection_boxes,
            render_widget.selection_glows,
        )
        return image

    def decorate_image(self, render_widget, image, c2w):
        if render_widget.selection_boxes:
            canvas = Image.fromarray(image)
            for number, (region, glow) in render_widget.selection_glows.items():
                canvas.paste(box_color(number), region, glow)
            draw = ImageDraw.Draw(canvas)
            for number, bounds in render_widget.selection_boxes.items():
                color = box_color(number)
                draw.rectangle(bounds, outline=color)
                draw.text(
                    (bounds[0] + 2, bounds[1] + 2),
                    str(number),
                    fill=color,
                    stroke_width=1,
                    stroke_fill=(0, 0, 0),
                )
            image[:] = np.asarray(canvas)
        super().decorate_image(render_widget, image, c2w)

    def frame_save_callback(self, render_widget):
        return partial(self._save_frame_boxes, boxes=render_widget.selection_boxes)

    @staticmethod
    def _save_frame_boxes(path, *, boxes):
        image_path = Path(path)
        sidecar = image_path.with_name(f"{image_path.stem}_box.json")
        coordinates = {
            number: dict(zip(("x_min", "y_min", "x_max", "y_max"), bounds))
            for number, bounds in boxes.items()
        }
        metadata = {
            "box": next(iter(coordinates.values())) if len(coordinates) == 1 else None,
            "boxes": [
                {"index": number, **bounds} for number, bounds in coordinates.items()
            ],
        }
        sidecar.write_text(json.dumps(metadata) + "\n", encoding="utf-8")

    def frame_presented(self, render_widget):
        self.displayed_projection = render_widget.projection

    def add_toolbar_controls(self, toolbar, render_widget, QtCore, QtWidgets):
        spacer = QtWidgets.QWidget(toolbar)
        spacer.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        toolbar.addWidget(spacer)

        class BoxNumberInput(QtWidgets.QSpinBox):
            def keyPressEvent(self, event):
                super().keyPressEvent(event)
                if event.key() in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                    render_widget.setFocus()

        swatch = QtWidgets.QLabel(toolbar)
        swatch.setFixedSize(12, 12)
        toolbar.addWidget(swatch)
        box_label = QtWidgets.QLabel("Box", toolbar)
        number_input = BoxNumberInput(toolbar)
        number_input.setObjectName("boxNumber")
        number_input.setAccessibleName("Active box number")
        number_input.setRange(1, _MAX_BOX_NUMBER)
        number_input.setValue(self.active_box)
        number_input.setKeyboardTracking(False)
        box_label.setBuddy(number_input)
        toolbar.addWidget(box_label)
        toolbar.addWidget(number_input)

        def set_active_box(number):
            self.active_box = number
            red, green, blue = box_color(number)
            swatch.setStyleSheet(
                f"background-color: rgb({red}, {green}, {blue}); border-radius: 2px;"
            )

        number_input.valueChanged.connect(set_active_box)
        set_active_box(self.active_box)

    def create_menu(self, render_widget, parent, QtCore, QtGui, QtWidgets):
        menu = super().create_menu(render_widget, parent, QtCore, QtGui, QtWidgets)
        count = QtWidgets.QLabel()
        menu.layout().addRow("Selected Gaussians", count)

        def update_count():
            count.setText(str(sum(len(ids) for ids in self.boxes.values())))

        update_count()
        shortcut = QtGui.QShortcut(QtGui.QKeySequence(self.deselect_key), render_widget)
        shortcut.setContext(QtCore.Qt.WidgetShortcut)
        shortcut.setAutoRepeat(False)
        glow_shortcut = QtGui.QShortcut(
            QtGui.QKeySequence(self.glow_key), render_widget
        )
        glow_shortcut.setContext(QtCore.Qt.WidgetShortcut)
        glow_shortcut.setAutoRepeat(False)

        def toggle_glow():
            if not render_widget.paused:
                self.glow_enabled = not self.glow_enabled

        glow_shortcut.activated.connect(toggle_glow)

        def change_selection_at(pos, *, deselect_only=False, add_only=False):
            projection = self.displayed_projection
            if projection is None or render_widget.paused or render_widget.dragging:
                return
            if not render_widget.rect().contains(pos):
                return
            width, height, left, top = render_widget._render_rect()
            x = (pos.x() - left) / width
            y = (pos.y() - top) / height
            if not (0 <= x < 1 and 0 <= y < 1):
                return
            x *= projection.width
            y *= projection.height
            number = self.active_box
            selected = self.boxes.get(number, ())
            if deselect_only:
                index = projection.nearest_selected(x, y, selected)
            else:
                index = projection.pick(int(x), int(y))
            if index is None or (add_only and index in selected):
                return

            boxes = self.boxes.copy()
            adding = index not in selected
            if adding:
                for other_number, ids in self.boxes.items():
                    if index in ids:
                        remaining = tuple(item for item in ids if item != index)
                        if remaining:
                            boxes[other_number] = remaining
                        else:
                            del boxes[other_number]
                        break
                boxes[number] = tuple(sorted((*selected, index)))
            elif len(selected) == 1:
                del boxes[number]
            else:
                boxes[number] = tuple(item for item in selected if item != index)
            try:
                self._save_boxes(boxes)
            except OSError as error:
                QtWidgets.QMessageBox.warning(
                    parent, "Could not save selections", str(error)
                )
                return
            self.boxes = boxes
            update_count()
            action = "Added to" if adding else "Removed from"
            print(f"{action} box {number}: Gaussian {index}")

        shortcut.activated.connect(
            lambda: change_selection_at(
                render_widget.mapFromGlobal(QtGui.QCursor.pos()), deselect_only=True
            )
        )

        paint_key = QtGui.QKeySequence(self.paint_key)[0].key()

        class SelectionInputFilter(QtCore.QObject):
            painting = False

            def eventFilter(self, watched, event):
                event_type = event.type()
                if (
                    event_type
                    in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease)
                    and event.key() == paint_key
                ):
                    if not event.isAutoRepeat():
                        self.painting = (
                            event_type == QtCore.QEvent.Type.KeyPress
                            and not render_widget.paused
                        )
                        if self.painting:
                            change_selection_at(
                                render_widget.mapFromGlobal(QtGui.QCursor.pos()),
                                add_only=True,
                            )
                    return True
                if event_type == QtCore.QEvent.Type.FocusOut:
                    self.painting = False
                if self.painting and event_type == QtCore.QEvent.Type.MouseMove:
                    change_selection_at(event.position().toPoint(), add_only=True)
                if (
                    event_type == QtCore.QEvent.Type.MouseButtonPress
                    and event.button() == QtCore.Qt.MouseButton.RightButton
                ):
                    change_selection_at(event.position().toPoint())
                    return True
                return super().eventFilter(watched, event)

        self.input_filter = SelectionInputFilter(render_widget)
        render_widget.setMouseTracking(True)
        render_widget.installEventFilter(self.input_filter)
        return menu
