"""Two-frame SmokeyNet variants. Input order is always previous, current."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34


def head(width):
    return nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 64),
                         nn.ReLU(), nn.Linear(64, 1))


class SmokeyNet(nn.Module):
    def __init__(self, plan, pretrained=True):
        super().__init__()
        if plan not in ("A", "B"):
            raise ValueError(plan)
        self.full = plan == "A"
        if self.full:
            self.cnn = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.cnn.fc = nn.Linear(512, 960)
            self.temporal = nn.LSTM(960, 960, num_layers=2, batch_first=True)
            self.patch = nn.Sequential(nn.Linear(960, 900), nn.Linear(900, 516))
            self.tile_heads = nn.ModuleList([head(960), head(960), head(516)])
            tiles, width, heads, layers, ff = 45, 516, 6, 6, 1536
        else:
            self.projection = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU())
            self.temporal = nn.LSTM(128, 128, batch_first=True)
            self.patch = nn.Identity()
            tiles, width, heads, layers, ff = 24, 128, 4, 2, 384
        self.cls = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.pos = nn.Parameter(torch.randn(1, tiles + 1, width) * .02)
        block = nn.TransformerEncoderLayer(width, heads, ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.vit = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(width),
                                         enable_nested_tensor=False)
        for layer in self.vit.layers:
            for p in layer.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.classifier = head(width)

    def forward(self, x):
        b, steps, tiles = x.shape[:3]
        if steps != 2 or tiles != self.pos.shape[1] - 1:
            raise ValueError("Expected two aligned frames with the configured tile count")
        if self.full:
            feat = self.cnn(x.flatten(0, 2)).view(b, steps, tiles, -1)
        else:
            feat = self.projection(x)
        seq = feat.transpose(1, 2).reshape(b * tiles, 2, -1)
        hidden = self.temporal(seq)[0][:, -1].reshape(b, tiles, -1)
        tokens = torch.cat([self.cls.expand(b, -1, -1), self.patch(hidden)], dim=1)
        encoded = self.vit(tokens + self.pos)
        logits = self.classifier(encoded[:, 0]).squeeze(-1)
        aux = None
        if self.full:
            aux = torch.cat([h(z) for h, z in zip(self.tile_heads,
                            (feat[:, -1], hidden, encoded[:, 1:]))], dim=-1)
        return logits, aux


def objective(logits, aux, labels, tile_labels):
    # Normalized auxiliary losses keep the scale stable for partially labeled batches.
    if aux is None:
        return F.binary_cross_entropy_with_logits(logits, labels)
    image = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=labels.new_tensor(5.))
    known = tile_labels >= 0
    y = tile_labels.clamp_min(0).unsqueeze(-1).expand_as(aux)
    losses = F.binary_cross_entropy_with_logits(aux, y, pos_weight=labels.new_tensor(40.), reduction="none")
    return image + (losses.mean(-1) * known).mean()
