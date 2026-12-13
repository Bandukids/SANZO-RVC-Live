"""Export a trusted pitch-guided RVC voice and HuBERT with 48 kHz mobile output."""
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
        self.v1 = model.v1
        self.rate = model.sr
        self.register_buffer("length", torch.tensor([100]))
        self.register_buffer("speaker", torch.tensor([0]))

    def forward(self, wave, pitch, hz):
        feats = self.encoder(wave).last_hidden_state
        if self.v1:
            feats = self.encoder.final_proj(feats)
        feats = feats.repeat_interleave(2, dim=1)
        padded = torch.cat((feats, feats[:, -1:].expand(-1, 2, -1)), 1)
        audio = self.gen.infer(padded, self.length, pitch, hz, self.speaker)[0]
        if self.rate != 48000:
            audio = torch.nn.functional.interpolate(audio,size=48000,mode='linear',align_corners=False)
        return audio[:, 0]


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
    if voice in v.FILES and v.digest(voice) != v.FILES[voice][1]:
        raise ValueError('内置音色校验失败')
    if voice in v.PACK_FILES:
        v.PACK_FILES[voice].verify(voice)
    if output.exists() or output.suffix.lower() != '.onnx':
        raise ValueError('请选择尚不存在的 .onnx 文件名。')
    torch.set_num_threads(4)
    # The phone supplies its own pitch input. RMVPE is not part of the graph.
    model = v.RVC(voice, print, method='自相关')
    if not model.has_pitch or model.sr not in (32000,40000,48000):
        raise ValueError('请选择带 F0 的 RVC v1 或 v2 音色，支持 32、40、48 kHz。')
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


def choose():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    window = tk.Tk()
    window.withdraw()
    try:
        source = filedialog.askopenfilename(
            title="选择已授权且带 F0 的 RVC v1 或 v2 音色", initialdir=str(v.ASSETS),
            filetypes=[("RVC 模型", "*.pth *.pt")])
        if not source:
            return
        voice = Path(source).resolve()
        folder = v.ASSETS / "mobile"
        folder.mkdir(exist_ok=True)
        output = folder / (voice.stem + ".onnx")
        n = 1
        while output.exists():
            n += 1
            output = folder / f"{voice.stem} ({n}).onnx"
        if not messagebox.askokcancel("导出安卓音色",
                f"将生成 {output.name}。请预留约 1 GB 空间。转换时请保持此窗口开启。"):
            return
        export(voice, output)
        messagebox.showinfo("导出成功", f"把这个文件复制到手机，在应用里选择「导入音色」。\n\n{output}")
        if sys.platform == "win32":
            os.startfile(str(folder))
    except Exception as exc:
        messagebox.showerror("无法导出", str(exc))
        raise
    finally:
        window.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--choose', action='store_true', help='Open the Windows voice picker')
    parser.add_argument('--voice', type=Path, default=v.DEMO)
    parser.add_argument('--out',type=Path,default=v.ASSETS/'mobile'/'SANZO-v2.onnx')
    args = parser.parse_args()
    if args.choose:
        choose()
    else:
        export(args.voice.resolve(), args.out.resolve())
