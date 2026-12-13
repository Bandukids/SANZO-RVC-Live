"""16 kHz RMVPE inference compatible with RVC-Project 2.2.231006 (infer/LICENSE)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mel_bank(rate, n_fft, htk=False):
    # Slaney area normalization. RMVPE uses HTK band spacing, RVC training Slaney.
    if htk:
        edges = np.geomspace(730, 700 + rate/2, 130) - 700
    else:
        step = np.log(6.4)/27
        m = np.linspace(0, 15 + np.log(rate/2000)/step, 130)
        edges = np.where(m < 15, m*1000/15, 1000*np.exp((m-15)*step))
    freq = np.fft.rfftfreq(n_fft, 1/rate)
    low, mid, high = (edges[i:i+128, None] for i in range(3))
    triangles = np.minimum((freq-low)/(mid-low), (high-freq)/(high-mid))
    return torch.from_numpy((triangles.clip(min=0)*2/(high-low)).astype('float32'))


class Residual(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        layers = []
        for channels in (src, dst):
            layers.extend([nn.Conv2d(channels, dst, 3, padding=1, bias=False),
                           nn.BatchNorm2d(dst), nn.ReLU()])
        self.conv = nn.Sequential(*layers)
        self.shortcut = nn.Identity() if src == dst else nn.Conv2d(src, dst, 1)

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


def stage(src, dst, up=False):
    layer = nn.Module()
    blocks = nn.Sequential(Residual(src, dst), *(Residual(dst, dst) for _ in range(3)))
    if up:
        layer.conv1 = nn.Sequential(nn.ConvTranspose2d(src, dst, 3, 2, 1, 1, bias=False),
                                    nn.BatchNorm2d(dst), nn.ReLU())
        layer.conv2 = blocks
    else:
        layer.conv = blocks
    return layer


class PitchNet(nn.Module):
    def __init__(self):
        super().__init__()
        enc, middle, dec = nn.Module(), nn.Module(), nn.Module()
        self.unet = nn.Module()
        self.unet.encoder, self.unet.intermediate, self.unet.decoder = enc, middle, dec
        enc.bn = nn.BatchNorm2d(1)
        enc.layers = nn.ModuleList(stage(c, d) for c, d in zip((1,16,32,64,128),(16,32,64,128,256)))
        middle.layers = nn.ModuleList(stage(c, 512) for c in (256,512,512,512))
        dec.layers = nn.ModuleList(stage(c, c//2, True) for c in (512,256,128,64,32))
        self.cnn = nn.Conv2d(16, 3, 3, padding=1)
        self.fc = nn.ModuleList([nn.Module(), nn.Linear(512, 360)])
        self.fc[0].gru = nn.GRU(384, 256, batch_first=True, bidirectional=True)

    def forward(self, mel):
        x = self.unet.encoder.bn(mel.transpose(1,2)[:,None])
        skips = []
        for layer in self.unet.encoder.layers:
            skips.append(layer.conv(x))
            x = F.avg_pool2d(skips[-1], 2)
        for layer in self.unet.intermediate.layers:
            x = layer.conv(x)
        for layer in self.unet.decoder.layers:
            x = layer.conv2(torch.cat((layer.conv1(x), skips.pop()), 1))
        seq = self.cnn(x).transpose(1,2).flatten(2)
        return self.fc[1](self.fc[0].gru(seq)[0]).sigmoid()


class RMVPE:
    def __init__(self, path, device):
        self.device = device
        self.dtype = torch.float16 if device == 'cuda' else torch.float32
        self.net = PitchNet()
        self.net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.net.eval().to(device, self.dtype)
        self.window = torch.hann_window(1024, device=device)
        self.bank = mel_bank(16000, 1024, htk=True).to(device)
        self.bins = np.arange(-4, 5)

    @torch.inference_mode()
    def __call__(self, audio, frames, replay=None):
        return self.decode(self.predict(audio,replay),frames)

    def predict(self, audio, replay=None):
        x = torch.as_tensor(audio, dtype=torch.float32, device=self.device)
        spec = torch.stft(x, 1024, 160, window=self.window, return_complex=True).abs()
        mel = (self.bank @ spec).clamp_min(1e-5).log()
        padded = F.pad(mel, (0, -mel.size(1) % 32))
        inputs = padded[None].to(self.dtype)
        return replay('pitch',self.net,inputs) if replay else self.net(inputs)

    def decode(self, prediction, frames):
        probs = prediction[0, :frames].float().cpu().numpy()
        bins = np.argmax(probs, axis=1)[:,None] + self.bins
        weights = np.take_along_axis(np.pad(probs, ((0,0),(4,4))), bins+4, axis=1)
        centers = (bins*weights).sum(1)/np.maximum(1e-8, weights.sum(1))
        hz = 10*np.exp2((1997.3794084376191 + centers*20)/1200)
        return np.where(probs.max(1) > .03, hz, 0).astype('float32')
