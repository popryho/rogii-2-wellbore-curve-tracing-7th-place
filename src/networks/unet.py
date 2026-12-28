"""U-Net that marks the ink of the curves. Outputs per pixel: ink, an embedding that tells the curves apart, and the number of
curves drawn there. A GRU along the depth in the two deepest levels joins broken lines."""
import math
import os

import segmentation_models_pytorch as smp
import torch
from torch import nn

from common import WORK

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def model_file(name):
    return f"{WORK}/models/{name}.pt"


def save(data, path):
    """a stopped process does not leave half a file"""
    torch.save(data, path + ".tmp")
    os.replace(path + ".tmp", path)


class DepthRNN(nn.Module):
    """residual bidirectional GRU over the rows of every feature column"""

    def __init__(self, c, hidden):
        super().__init__()
        self.gru = nn.GRU(c, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Conv2d(2 * hidden, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        s = x.permute(0, 3, 2, 1).reshape(B * W, H, C)
        with torch.autocast("cuda", enabled=False):
            y, _ = self.gru(s.float())
        y = y.reshape(B, W, H, -1).permute(0, 3, 2, 1).contiguous()
        return x + self.proj(y.to(x.dtype))


class UnetDepthRNN(smp.Unet):
    rnn_levels = (4, 5)

    def __init__(self, **kw):
        super().__init__(**kw)
        ch = self.encoder.out_channels
        self.depth_rnn = nn.ModuleList([DepthRNN(ch[k], max(64, ch[k] // 2)) for k in self.rnn_levels])

    def encode(self, x):
        f = list(self.encoder(x))
        for m, k in zip(self.depth_rnn, self.rnn_levels):
            f[k] = m(f[k])
        return f

    def forward(self, x):
        return self.segmentation_head(self.decoder(self.encode(x)))

    def decode_levels(self, f):
        """output and the feature maps of all decoder levels"""
        shapes, feats = [t.shape[2:] for t in f][::-1], f[1:][::-1]
        y, levels = self.decoder.center(feats[0]), []
        for i, block in enumerate(self.decoder.blocks):
            y = block(y, *shapes[i + 1], skip_connection=feats[i + 1] if i + 1 < len(feats) else None)
            levels.append(y)
        return self.segmentation_head(y), levels


def build_unet(cfg, pretrained=False):
    """cfg: rnn, encoder, emb_dim (embedding channels), count (0 / 1: count channel)"""
    cls = UnetDepthRNN if cfg["rnn"] else smp.Unet
    return cls(encoder_name=cfg["encoder"], encoder_weights="imagenet" if pretrained else None, in_channels=3,
               classes=1 + cfg["emb_dim"] + cfg["count"])


def load_unet(name):
    ck = torch.load(model_file(name), map_location="cpu", weights_only=True)
    model = build_unet(ck["cfg"])
    model.load_state_dict(ck["weights"])
    return model, ck["cfg"]


def normalise(x, dev):
    """RGB values 0..255 (B, 3, H, W) -> network input"""
    x = x.to(dev, non_blocking=True).float()
    return ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)


def cosine_lr(step, steps, warm):
    """learning rate factor: linear warm-up, then a cosine down to 3 %"""
    return min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(step, steps) / steps)) * 0.97 + 0.03)
