import torch
from sympy import print_tree
from torch import nn
import torch.nn.functional as F
from blocks import RRDB, RRDB_block
import numpy as np
import functools

class Generator(nn.Module):
    def __init__(self, in_out_channels=3, nf=64, gc=32, rrdb_blocks=23, upsamples=3):
        super().__init__()

        # Generator will be trained on

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        self.conv1 = nn.Conv2d(in_out_channels, nf, 3, 1, 1)

        self.rrdb_layers = nn.ModuleList()
        for i in range(rrdb_blocks):
            self.rrdb_layers.append(RRDB(nf, gc))

        self.conv_trunk = nn.Conv2d(nf, nf, 3, 1, 1)

        self.upsamples_blocks = nn.ModuleList()
        for i in range(upsamples):
            upsample_block = nn.Conv2d(nf, nf, 3, 1, 1)
            self.upsamples_blocks.append(upsample_block)

        self.hr_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.fin_conv = nn.Conv2d(nf, in_out_channels, 3, 1, 1)

    def forward(self, x):
        out = self.lrelu(self.conv1(x))

        trunk = out
        for layer in self.rrdb_layers:
            trunk = layer(trunk)

        trunk_out = self.conv_trunk(trunk)
        fea = out + trunk_out

        for layer in self.upsamples_blocks:
            fea = F.interpolate(fea, scale_factor=2, mode="nearest")
            fea = self.lrelu(layer(fea))

        fea = self.lrelu(self.hr_conv(fea))
        res = torch.clamp(self.fin_conv(fea), 0, 1)

        return res

    def predict(self, x):
        self.eval()
        if len(x.shape) == 3:
            x = x.unsqueeze(0)

        with torch.no_grad():
            out = self.forward(x)

        res = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        res = (res * 255).astype(np.uint8)

        return res


# ----------------------------------------------------------------------------------------
# Original ESGAN generator

def make_layer(block, n_layers):
    layers = []
    for _ in range(n_layers):
        layers.append(block())
    return nn.Sequential(*layers)

class RRDBNet(nn.Module):
    def __init__(self, in_nc, out_nc, nf, nb, gc=32):
        super(RRDBNet, self).__init__()
        RRDB_block_f = functools.partial(RRDB_block, nf=nf, gc=gc)

        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.RRDB_trunk = make_layer(RRDB_block_f, nb)
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        #### upsampling
        self.upconv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.HRconv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.trunk_conv(self.RRDB_trunk(fea))
        fea = fea + trunk

        fea = self.lrelu(self.upconv1(F.interpolate(fea, scale_factor=2, mode='nearest')))
        fea = self.lrelu(self.upconv2(F.interpolate(fea, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.HRconv(fea)))

        return out

    def predict(self, x):
        self.eval()
        if len(x.shape) == 3:
            x = x.unsqueeze(0)

        with torch.no_grad():
            out = self.forward(x)

        res = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        res = (res * 255).astype(np.uint8)

        return res


generator = Generator(in_out_channels=3, nf=64, gc=32, rrdb_blocks=23, upsamples=2)
link = "weights/generator_gan.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
generator.load_state_dict(torch.load(link, map_location=device))
generator.to(device)

original_generator = RRDBNet(3, 3, 64, 23, gc=32)
link = "weights/ESRGAN.pth"
original_generator.load_state_dict(torch.load(link, map_location=device))
original_generator.to(device)

print("All keys match successfully!")