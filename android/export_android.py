"""Turn one trusted RVC v2 48 kHz voice and HuBERT into one mobile ONNX graph."""
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(os.getenv('SANZO_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
import voice_studio as v


class AndroidVoice(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder.cpu().float().eval()
        self.gen = model.gen.cpu().float().eval()
        self.register_buffer("length", torch.tensor([100]))
        self.register_buffer("speaker", torch.tensor([0]))

    def forward(self, wave, pitch, hz):
        feats = self.encoder(wave).last_hidden_state.repeat_interleave(2, dim=1)
        padded = torch.cat((feats, feats[:, -1:].expand(-1, 2, -1)), 1)
        return self.gen.infer(padded, self.length, pitch, hz, self.speaker)[0][:, 0]


def check(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    for freq in (180, 255):
        x = (.15*np.sin(2*np.pi*freq*np.arange(16000)/16000)).astype('f')
        p, h = v.f0_track(x, 100, 0)
        t = time.monotonic()
        y, = sess.run(None, {'wave': x[None], 'pitch': p[None], 'hz': h[None]})
        if y.shape != (1,48000) or not np.isfinite(y).all() or np.max(abs(y)) < 1e-6:
            raise ValueError("Invalid model output")
        print('ONNX CPU',freq,'Hz',y.shape,round(time.monotonic()-t,3),'s',flush=True)


def export(voice, output):
    if not v.HUB.is_file() or v.digest(v.HUB) != v.FILES[v.HUB][1]:
        raise ValueError('请先运行电脑端一键配置，准备匹配的 HuBERT。')
    if voice == v.DEMO and v.digest(voice) != v.FILES[v.DEMO][1]:
        raise ValueError('示例音色校验失败')
    if output.exists() or output.suffix.lower() != '.onnx':
        raise ValueError('请选择尚不存在的 .onnx 文件名。')
    torch.set_num_threads(4)
    model = v.RVC(voice, print)
    if model.v1 or not model.has_pitch or model.sr != 48000:
        raise ValueError('目前仅支持 RVC v2，48 kHz，带 F0 的音色。')
    wrapper = AndroidVoice(model).eval()
    x = (.15*np.sin(2*np.pi*180*np.arange(16000)/16000)).astype('f')
    args = tuple(torch.from_numpy(a[None]) for a in (x, *v.f0_track(x,100,0)))
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp = output.with_suffix('.tmp.onnx')
    if tmp.exists():
        raise FileExistsError(tmp)
    try:
        with torch.no_grad():
            torch.onnx.export(wrapper,args,str(tmp),input_names=['wave','pitch','hz'],
                              output_names=['voice'],opset_version=17,dynamo=False,
                              external_data=False)
        del wrapper,model
        check(tmp)
        tmp.rename(output)
        print(output, output.stat().st_size, v.digest(output))
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice', type=Path, default=v.DEMO)
    parser.add_argument('--out',type=Path,default=v.ASSETS/'mobile'/'SANZO-v2.onnx')
    args = parser.parse_args()
    export(args.voice.resolve(), args.out.resolve())
