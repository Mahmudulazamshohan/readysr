"""RIFE IFNet architecture stub.

This module provides the IFNet class used by RIFE (Real-Time Intermediate
Flow Estimation) for frame interpolation. The architecture is a lightweight
encoder-decoder that estimates intermediate optical flows.

If the full RIFE architecture is not available, the frame_interpolation module
falls back to OpenCV optical flow interpolation.

To use the full RIFE model:
1. Download flownet.pkl from Practical-RIFE repository
2. This architecture will load the weights

Reference: https://github.com/hzwer/Practical-RIFE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.PReLU(out_planes),
    )


def deconv(in_planes, out_planes, kernel_size=4, stride=2, padding=1):
    return nn.Sequential(
        nn.ConvTranspose2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                           padding=padding, bias=True),
        nn.PReLU(out_planes),
    )


class IFBlock(nn.Module):
    """Single scale flow estimation block."""

    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
            conv(c, c),
        )
        self.lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x, flow, scale):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = (F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
                    * (1.0 / scale))
            x = torch.cat((x, flow), 1)
        x = self.conv0(x)
        x = self.convblock(x) + x
        tmp = self.lastconv(x)
        tmp = F.interpolate(tmp, scale_factor=scale * 2, mode="bilinear", align_corners=False)
        flow = tmp[:, :4] * scale * 2
        mask = tmp[:, 4:5]
        return flow, mask


class IFNet(nn.Module):
    """RIFE IFNet - multi-scale flow estimation network.

    Generates intermediate frames by estimating bidirectional optical flows
    at multiple scales and warping the input frames.
    """

    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(6 + 1, c=240)
        self.block1 = IFBlock(13 + 4 + 1, c=150)
        self.block2 = IFBlock(13 + 4 + 1, c=90)
        self.block_tea = IFBlock(13 + 4 + 1, c=90)

    def forward(self, img0, img1, timestep=None, scale_list=[8, 4, 2, 1]):
        """Estimate intermediate frame at given timestep.

        Args:
            img0: First frame tensor [B, 3, H, W] in [0, 1].
            img1: Second frame tensor [B, 3, H, W] in [0, 1].
            timestep: Temporal position between frames (0 to 1). Default 0.5.
            scale_list: Multi-scale factors for flow estimation.

        Returns:
            Interpolated frame tensor [B, 3, H, W] in [0, 1].
        """
        if timestep is None:
            timestep = torch.tensor([0.5], device=img0.device)
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor([timestep], device=img0.device)

        B, C, H, W = img0.shape
        t_map = timestep.view(B, 1, 1, 1).expand(B, 1, H, W)

        warped_img0 = img0
        warped_img1 = img1
        flow = None

        block_list = [self.block0, self.block1, self.block2, self.block_tea]

        for i, (block, scale) in enumerate(zip(block_list, scale_list)):
            if flow is None:
                flow_input = torch.cat((img0, img1, t_map), 1)
                flow_d, mask_d = block(flow_input, None, scale=scale)
            else:
                flow_input = torch.cat((warped_img0, warped_img1, t_map, mask, flow), 1)
                flow_d, mask_d = block(flow_input, flow, scale=scale)

            flow = flow + flow_d if flow is not None else flow_d
            mask = mask_d

            # Warp images with current flow estimate
            warped_img0 = self._warp(img0, flow[:, :2])
            warped_img1 = self._warp(img1, flow[:, 2:4])

        mask = torch.sigmoid(mask)
        merged = warped_img0 * mask + warped_img1 * (1 - mask)
        return merged.clamp(0, 1)

    @staticmethod
    def _warp(img, flow):
        """Backward warp an image using optical flow."""
        B, C, H, W = img.shape
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=img.device, dtype=torch.float32),
            torch.arange(W, device=img.device, dtype=torch.float32),
            indexing="ij",
        )
        grid_x = grid_x.unsqueeze(0).expand(B, -1, -1) + flow[:, 0]
        grid_y = grid_y.unsqueeze(0).expand(B, -1, -1) + flow[:, 1]

        # Normalize to [-1, 1]
        grid_x = 2.0 * grid_x / (W - 1) - 1.0
        grid_y = 2.0 * grid_y / (H - 1) - 1.0
        grid = torch.stack((grid_x, grid_y), dim=-1)

        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
