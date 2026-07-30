"""U-Net and Attention U-Net (Oktay et al., 2018) in PyTorch."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, p_drop=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, cin, cout, p_drop):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(cin, cout, p_drop)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, cin, cout, p_drop, attention=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.attention = attention
        if attention:
            self.att = AttentionGate(cout, cout, max(4, cout // 2))
        self.conv = ConvBlock(cin, cout, p_drop)

    def forward(self, x, skip):
        x = self.up(x)
        if self.attention:
            skip = self.att(skip, x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class AttentionGate(nn.Module):
    """Additive attention gate (Oktay et al., 2018), Eqs. (1)-(3) of paper."""

    def __init__(self, f_skip, f_gate, f_int):
        super().__init__()
        self.W_x = nn.Conv2d(f_skip, f_int, 1, bias=False)
        self.W_g = nn.Conv2d(f_gate, f_int, 1, bias=False)
        self.psi = nn.Conv2d(f_int, 1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.last_alpha = None

    def forward(self, x, g):
        q = self.relu(self.W_x(x) + self.W_g(g))
        alpha = self.sigmoid(self.psi(q))
        # Retained for the qualitative corruption analysis.  Detaching avoids
        # retaining an autograd graph during training or MC-dropout inference.
        self.last_alpha = alpha.detach()
        return x * alpha


class UNet(nn.Module):
    """U-Net with dropout restricted to the deep (semantic) blocks, following
    standard MC-dropout practice for segmentation: low-level feature extractors
    (enc1, enc2, dec1, dec2) are deterministic, while the bottleneck and deep
    decoder blocks carry dropout for epistemic uncertainty estimation."""

    def __init__(self, in_ch=4, out_ch=4, base=16, p_drop=0.1, attention=False):
        super().__init__()
        b = base
        self.enc1 = ConvBlock(in_ch, b, 0.0)
        self.enc2 = Down(b, b * 2, 0.0)
        self.enc3 = Down(b * 2, b * 4, p_drop)
        self.enc4 = Down(b * 4, b * 8, p_drop)
        self.bottleneck = Down(b * 8, b * 16, p_drop)
        self.dec4 = Up(b * 16, b * 8, p_drop, attention)
        self.dec3 = Up(b * 8, b * 4, p_drop, attention)
        self.dec2 = Up(b * 4, b * 2, 0.0, attention)
        self.dec1 = Up(b * 2, b, 0.0, attention)
        self.head = nn.Conv2d(b, out_ch, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b = self.bottleneck(s4)
        d = self.dec4(b, s4)
        d = self.dec3(d, s3)
        d = self.dec2(d, s2)
        d = self.dec1(d, s1)
        return self.head(d)


class ResidualBlock(nn.Module):
    """Two-convolution residual block used by the 2D ResUNet baseline."""

    def __init__(self, cin, cout, p_drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Identity() if cin == cout else
                     nn.Conv2d(cin, cout, 1, bias=False))
        self.drop = nn.Dropout2d(p_drop)

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.drop(x)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class ResUNet(nn.Module):
    """Parameter-matched 2D residual U-Net third baseline.

    Dropout follows the same deep-block-only policy used by U-Net variants,
    making its MC-dropout comparison fair rather than architectural confounded.
    """

    def __init__(self, in_ch=4, out_ch=4, base=16, p_drop=0.1):
        super().__init__()
        b = base
        self.enc1 = ResidualBlock(in_ch, b)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualBlock(b, b * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualBlock(b * 2, b * 4, p_drop)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResidualBlock(b * 4, b * 8, p_drop)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = ResidualBlock(b * 8, b * 16, p_drop)
        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.dec4 = ResidualBlock(b * 16, b * 8, p_drop)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.dec3 = ResidualBlock(b * 8, b * 4, p_drop)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.dec2 = ResidualBlock(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.dec1 = ResidualBlock(b * 2, b)
        self.head = nn.Conv2d(b, out_ch, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))
        d4 = self.dec4(torch.cat([s4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([s3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([s2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([s1, self.up1(d2)], dim=1))
        return self.head(d1)


def build(name, in_ch=4, out_ch=4, base=16, p_drop=0.1):
    if name.lower() in ("resunet", "res_unet", "residual_unet"):
        return ResUNet(in_ch, out_ch, base, p_drop)
    att = name.lower() in ("attn", "attention", "attn_unet", "attention_unet")
    return UNet(in_ch, out_ch, base, p_drop, attention=att)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def enable_mc_dropout(model):
    """Activate only dropout layers (BN stays in eval mode) for MC inference."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()
