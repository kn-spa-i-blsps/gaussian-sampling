"""Water rendering with selection masks and the projection used for picking."""

import torch
from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels

from gaussiansampler.sampling.water_gsplat_renderer import WaterGsplatRenderer

_ALPHA_THRESHOLD = 1 / 255


class SplatProjection:
    def __init__(self, metadata):
        self.centers = metadata["means2d"][0]
        self.radii = metadata["radii"][0]
        self.conics = metadata["conics"][0]
        self.depths = metadata["depths"][0]
        self.opacities = metadata["opacities"][0]
        self.tile_size = metadata["tile_size"]
        self.tile_offsets = metadata["isect_offsets"][0].flatten()
        self.tile_width = metadata["tile_width"]
        self.tile_splats = metadata["flatten_ids"]
        self.width = metadata["width"]
        self.height = metadata["height"]

    def _tile_ids(self, tile_x, tile_y):
        tile = tile_y * self.tile_width + tile_x
        offsets = self.tile_offsets[tile : tile + 2].tolist()
        start = offsets[0]
        end = offsets[1] if len(offsets) == 2 else self.tile_splats.numel()
        return self.tile_splats[start:end].long()

    @torch.no_grad()
    def pick(self, x, y):
        """Return the closest projected center among splats visible at this pixel."""
        ids = self._tile_ids(x // self.tile_size, y // self.tile_size)
        if not ids.numel():
            return None

        # The rasterizer samples pixel centers and lists tile intersections
        # front to back. Use its ellipse and accumulated transmittance.
        pixel = self.centers.new_tensor((x + 0.5, y + 0.5))
        delta = self.centers[ids] - pixel
        dx, dy = delta.unbind(-1)
        a, b, c = self.conics[ids].unbind(-1)
        sigma = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
        alpha = (self.opacities[ids] * (-sigma).exp()).clamp(max=0.999)
        alpha = torch.where((sigma >= 0) & (alpha >= _ALPHA_THRESHOLD), alpha, 0)
        remaining = (1 - alpha).cumprod(dim=0)
        transmission = torch.cat((remaining.new_ones(1), remaining[:-1]))
        visible = (alpha * transmission >= _ALPHA_THRESHOLD) & (remaining > 1e-4)
        scores = delta.square().sum(dim=-1).masked_fill(~visible, torch.inf)
        index = scores.argmin()
        if torch.isfinite(scores[index]).item():
            return ids[index].item()
        return None

    @torch.no_grad()
    def nearest_selected(self, x, y, selection):
        if not selection:
            return None
        ids = torch.as_tensor(selection, device=self.centers.device)
        valid = (self.radii[ids] > 0).all(dim=-1)
        ids = ids[valid]
        if not ids.numel():
            return None
        cursor = self.centers.new_tensor((x, y))
        nearest = (self.centers[ids] - cursor).square().sum(dim=-1).argmin()
        return ids[nearest].item()

    def bounding_box(self, indices):
        radii = self.radii[indices]
        invalid = (radii <= 0).any(dim=-1, keepdim=True)
        centers = self.centers[indices]
        lower = (centers - radii).masked_fill(invalid, torch.inf).amin(dim=0).floor()
        upper = (centers + radii).masked_fill(invalid, -torch.inf).amax(dim=0).ceil()
        x_min, y_min, x_max, y_max = torch.cat((lower, upper)).tolist()
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(self.width - 1, x_max), min(self.height - 1, y_max)
        if x_min > x_max or y_min > y_max:
            return None
        return int(x_min), int(y_min), int(x_max), int(y_max)

    def render_selection_mask(self, indices, bounds):
        """Rasterize selected splats in isolation so the glow shows through terrain."""
        tile_size = self.tile_size
        x_min, y_min, x_max, y_max = bounds
        left, top = x_min // tile_size * tile_size, y_min // tile_size * tile_size
        tile_width = x_max // tile_size - x_min // tile_size + 1
        tile_height = y_max // tile_size - y_min // tile_size + 1
        width = min(tile_width * tile_size, self.width - left)
        height = min(tile_height * tile_size, self.height - top)

        # Preserve the scene's tile boundaries and pixel sampling in the crop.
        centers = self.centers[indices][None] - self.centers.new_tensor((left, top))
        opacities = self.opacities[indices][None]
        _, intersections, splat_ids = isect_tiles(
            centers,
            self.radii[indices][None],
            self.depths[indices][None],
            tile_size,
            tile_width,
            tile_height,
        )
        offsets = isect_offset_encode(intersections, 1, tile_width, tile_height)
        _, alpha = rasterize_to_pixels(
            centers,
            self.conics[indices][None],
            torch.zeros_like(opacities[..., None]),
            opacities,
            width,
            height,
            tile_size,
            offsets,
            splat_ids,
        )
        return (alpha[0, ..., 0].clamp(0, 1) * 255).byte().cpu().numpy(), (left, top)


class TrackedWaterRenderer(WaterGsplatRenderer):
    def __init__(self, ply_path):
        self.projection = None
        super().__init__(ply_path)

    def _rasterize(self, c2w, K, width, height, bg_color, render_mode):
        image, _, metadata = self._rasterize_with_metadata(
            c2w, K, width, height, bg_color, render_mode
        )
        self.projection = SplatProjection(metadata)
        return image
