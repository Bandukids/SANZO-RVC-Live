from pathlib import Path
from functools import lru_cache
from math import gcd
from time import perf_counter
from typing import NamedTuple
import hashlib, os, queue, threading, json, webbrowser, traceback
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from http.client import IncompleteRead
from urllib.parse import quote
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import sounddevice as sd
from scipy import signal, ndimage
from voice_packs import VoicePack

HOME = Path(__file__).resolve().parent
ASSETS = HOME / 'models'
ASSETS.mkdir(exist_ok=True)
PREF = HOME / 'voice-settings.json'
YY = Path(os.getenv('YY_EXE', r'C:\Program Files\Duowan\YY\yy\YY.exe'))
HUB = ASSETS / 'pytorch_model.bin'
DEMO = ASSETS / 'youzhanv2-xi.pth'
PITCH_NET = ASSETS / 'rmvpe.pt'
GENERATOR = ASSETS / 'f0G48k.pth'
DISCRIMINATOR = ASSETS / 'f0D48k.pth'
LIBRARY = ASSETS / 'library'
FILES = {
    PITCH_NET: ('rmvpe/rmvpe.pt', '6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193'),
    GENERATOR: ('pretrained/v2/f0G48k.pth', 'b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4'),
    DISCRIMINATOR: ('pretrained/v2/f0D48k.pth', '2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748'),
    HUB: ('hubert/hubert_base/pytorch_model.bin', 'cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5'),
    DEMO: ('voices/youzhanv2-xi/youzhanv2-xi.pth', '88ad512ce774a929972ed27650aa80687fbe220ecdc20809a164c65dca4a408c'),
}
SOURCES = (
    ('魔搭', 'https://www.modelscope.cn/models/licyks/rvc-model/resolve/master/'),
    ('Hugging Face', 'https://huggingface.co/licyk/rvc-model/resolve/main/'),
)
CABLE = 'https://vb-audio.com/Cable/'
INSTALLER = HOME/'VB-CABLE-46'/'VBCABLE_Setup_x64.exe'
CATALOG = json.loads((HOME/'voices.json').read_text('utf8'))
CATALOG.update(json.loads((HOME/'genshin.json').read_text('utf8')))
CATALOG.update(json.loads((HOME/'mygo.json').read_text('utf8')))
REMOTE = {}
PACKS = {}
PACK_FILES = {}
DIRECT_FILES = {}
for name,row in CATALOG.items():
    if 'archive' in row:
        pack = PACKS[name] = VoicePack(LIBRARY,name,row)
        for member in pack.files:
            PACK_FILES[member] = pack
        FILES[pack.archive] = row['archive'][0],pack.sha
        REMOTE[pack.archive] = row['repo'],pack.size
        continue
    DIRECT_FILES[name] = []
    for kind in ('model','index'):
        if kind in row:
            remote,size,sha = row[kind]
            # Wanlau publishes the two members separately, with different stems.
            # Give each voice a common local stem so index pairing stays exact.
            target = (LIBRARY/row['category']/(name+Path(remote).suffix)
                      if row.get('category') else LIBRARY/Path(remote).name)
            DIRECT_FILES[name].append(target)
            FILES[target] = remote,sha
            REMOTE[target] = row['repo'],size

def online_files(name):
    if name in PACKS:
        return list(PACKS[name].files)
    return list(DIRECT_FILES[name])

class DownloadError(ValueError):
    pass

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verified_installer():
    # Pin the entire extracted vendor pack, including its INF, catalog and driver.
    folder = INSTALLER.parent
    try:
        entries = sorted(folder.iterdir())
        if any(not f.is_file() or f.is_symlink() or f.stat().st_size>2_000_000 for f in entries):
            return False
        data = b''.join(f.name.encode()+bytes.fromhex(digest(f)) for f in entries)
        return hashlib.sha256(data).hexdigest()=='1ecd3bedf388952aec75ce075144e48c671a73d2afd015a21f07bb495c3f22dd'
    except OSError:
        return False

def download_folders():
    folders = [Path.home()/'Downloads']
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                    r'Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders') as key:
                target = winreg.QueryValueEx(key,'{374DE290-123F-4565-9164-39C4925E467B}')[0]
                folders.insert(0, Path(os.path.expandvars(target)))
        except OSError:
            pass
    return list(dict.fromkeys(folders))

def imported(p, report, stop):
    """Only consider known public files with matching digests, including Edge's numbered copies."""
    import shutil
    expected = FILES[p][1]
    if p.exists():
        if digest(p) != expected:
            raise ValueError(f'{p.name} 校验失败。请将原文件移出 models 后再试。')
        return True
    for folder in download_folders():
        for source in [folder/p.name, *folder.glob(p.stem+' (*)'+p.suffix)]:
            if stop.is_set():
                return False
            if not source.is_file():
                continue
            report('正在校验已下载文件  '+source.name)
            if digest(source) != expected:
                continue
            temp = p.with_suffix(p.suffix+'.importing')
            shutil.copyfile(source,temp)
            if digest(temp) != expected:
                raise ValueError('复制时文件发生变化，请稍后重试。')
            temp.rename(p)
            return True
    return False

def fetch(p, report, stop):
    remote, expected = FILES[p]
    p.parent.mkdir(parents=True,exist_ok=True)
    sources,limit = SOURCES,300_000_000
    if p in REMOTE:
        repo,limit = REMOTE[p]
        sources = [('Hugging Face','https://huggingface.co/'+repo)]
    if imported(p,report,stop):
        return
    temp = p.with_suffix(p.suffix+'.part')
    if temp.exists() and digest(temp)==expected:
        temp.rename(p)
        return
    failures = []
    for name,base in sources:
        url = base+quote(remote)
        if stop.is_set():
            return
        size = temp.stat().st_size if temp.exists() else 0
        headers = {'Range':f'bytes={size}-'} if size else {}
        report(name+('  ·  正在续传  ' if size else '  ·  正在连接  ')+p.name)
        try:
            with urlopen(Request(url,headers=headers),timeout=20) as src:
                if src.status not in (200,206):
                    raise ValueError('服务器未返回模型文件。')
                resumed = src.status==206
                if resumed and not src.headers.get('Content-Range','').startswith(f'bytes {size}-'):
                    raise ValueError('服务器返回的续传位置有误，已保留原有进度。')
                if not resumed:
                    size = 0
                length = int(src.headers.get('Content-Length') or 0)
                total = size+length if length else (limit if p in REMOTE else 0)
                if total>limit or 'text/html' in src.headers.get('Content-Type',''):
                    raise ValueError('模型站返回了错误的文件。请用浏览器下载。')
                with temp.open('ab' if resumed else 'wb') as fp:
                    while not stop.is_set():
                        data = src.read(256*1024)
                        if not data:
                            break
                        if fp.tell()+len(data)>limit:
                            raise ValueError('下载文件过大，已中止。')
                        fp.write(data)
                        pct = f'  {fp.tell()/total:.0%}' if total else ''
                        report(f'{name}  ·  {p.name}    {fp.tell()/1e6:.1f} MB{pct}')
                    if stop.is_set():
                        return
                    if total and fp.tell()<total:
                        raise IncompleteRead(b'',total-fp.tell())
            if digest(temp)!=expected:
                # Only discard the incomplete cache that we created.
                temp.unlink()
                raise ValueError('模型校验失败，未加载该文件。请重新下载。')
            temp.rename(p)
            return
        except (OSError,IncompleteRead,ValueError) as err:
            if isinstance(err, HTTPError) and err.code==416:
                temp.unlink(missing_ok=True)
            if isinstance(err,(FileNotFoundError,PermissionError)):
                raise
            if stop.is_set():
                return
            failures.append(f'{name}  ·  {str(err)[:100]}')
    raise DownloadError(p.name+' 下载未完成。\n'+'\n'.join(failures))

def pitch_bins(hz,shift):
    hz = hz * 2**(shift/12)
    mel = lambda z: 1127*np.log1p(z/700)
    coarse = 1+254*(mel(hz)-mel(50))/(mel(1100)-mel(50))
    return np.rint(coarse.clip(1,255)).astype('int64'), hz.astype('float32')

def f0_track(audio, frames, shift, predictor=None):
    if predictor is not None:
        return pitch_bins(predictor(audio,frames),shift)
    # Normalized autocorrelation with local maxima and parabolic interpolation.
    y = np.pad(audio,(320,320))
    a = np.lib.stride_tricks.sliding_window_view(y,640)[::160][:frames]
    a = a - a.mean(1, keepdims=True)
    power = np.abs(np.fft.rfft(a,1024))**2
    ac = np.fft.irfft(power,1024)[:,:322]
    e = np.pad(np.cumsum(a*a,axis=1),((0,0),(1,0)))
    lag = np.arange(322)
    score = 2*ac / (e[:,640-lag] + e[:,-1:] - e[:,lag] + 1e-8)
    s = score[:,1:-1]
    good = (s > score[:,:-2]) & (s >= score[:,2:]) & (lag[1:-1] >= 16)
    peaks = np.where(good,s,0)
    best = peaks.max(axis=1,keepdims=True)
    idx = (peaks >= np.maximum(.52,.9*best)).argmax(1)+1
    row = np.arange(len(idx))
    l,m,r = (score[row,idx+i] for i in (-1,0,1))
    frac = np.clip((l-r)/(2*(l-2*m+r)+1e-8),-.5,.5)
    hz = np.where((idx>1) & (ac[:,0]>.0003),16000/(idx+frac),0)
    return pitch_bins(ndimage.median_filter(hz,size=3),shift)

def load_encoder(device,dtype,v1=False):
    import torch
    from transformers import HubertModel, HubertConfig
    state = torch.load(HUB,map_location='cpu',weights_only=True)
    state = {k.removeprefix('hubert.').replace('pos_conv_embed.conv.weight_g','pos_conv_embed.conv.parametrizations.weight.original0').replace('pos_conv_embed.conv.weight_v','pos_conv_embed.conv.parametrizations.weight.original1'):v for k,v in state.items()}
    def create():
        model = HubertModel(HubertConfig(conv_kernel=(10,3,3,3,3,2,2)))
        model.final_proj = torch.nn.Linear(768,256)
        return model

    # The pinned checkpoint supplies every parameter. Skip random initialization
    # and the extra CPU copy, but keep the original loader for older libraries
    # and checkpoints with optional parameters or non-persistent buffers.
    try:
        with torch.device('meta'):
            encoder = create()
        encoder.load_state_dict(state,strict=False,assign=True)
        if any(x.is_meta for x in (*encoder.parameters(),*encoder.buffers())):
            encoder = None
    except (TypeError, RuntimeError, NotImplementedError):
        encoder = None
    if encoder is None:
        encoder = create()
        missing,_ = encoder.load_state_dict(state,strict=False)
        bad = [k for k in missing if k!='masked_spec_embed' and (v1 or not k.startswith('final_proj'))]
        if bad:
            raise ValueError('HuBERT 权重不匹配，请使用内置下载。'+bad[0])
    encoder.encoder.layers = encoder.encoder.layers[:9 if v1 else 12]
    return encoder.eval().to(device=device,dtype=dtype)

def pitch_predictor(device,method,report):
    if method=='自相关' or (method=='自动' and (device!='cuda' or not PITCH_NET.is_file())):
        return None
    if not PITCH_NET.is_file() or digest(PITCH_NET)!=FILES[PITCH_NET][1]:
        raise ValueError('RMVPE 权重缺失或校验失败，请在声音设置中下载或改用自相关。')
    report('正在加载 RMVPE 音高模型…')
    from pitch_model import RMVPE
    return RMVPE(PITCH_NET,device)

def custom_voice(path):
    return path.is_relative_to(LIBRARY) and path not in REMOTE and path not in PACK_FILES

def library_files():
    # Discovery only inspects filenames and metadata. Load weights on demand.
    for folder,dirs,files in os.walk(LIBRARY):
        parent = Path(folder)
        dirs[:] = [d for d in dirs if not d.startswith('.') and d!='__MACOSX'
                   and not (parent/d).is_symlink() and not getattr(parent/d,'is_junction',lambda:False)()]
        for name in files:
            path = parent/name
            if name.startswith(('.','~')) or path.suffix.lower() not in ('.pth','.pt'):
                continue
            if path.stem.startswith(('G_','D_')) and path.stem[2:].isdigit():
                continue
            if path.is_symlink() or not path.is_file():
                continue
            if path in PACK_FILES and not PACK_FILES[path].manifest():
                continue
            yield path

def local_voices(current,trained):
    # Keep existing catalog identifiers. A folder-qualified key lets two
    # user models with the same filename be selected independently.
    voices = {}
    def add(key,path):
        try:
            stat = path.stat()
        except OSError:
            return
        while key in voices:
            key = './'+key
        voices[key] = (path,stat.st_mtime_ns)

    if DEMO.is_file():
        add(DEMO.name,DEMO)
    personal = []
    for path in library_files():
        if custom_voice(path):
            personal.append(path)
        else:
            add(path.name,path)
    for path in trained.glob('*.pth'):
        if path.is_file():
            add(path.name,path)
    for path in personal:
        add(path.relative_to(LIBRARY).as_posix(),path)
    if (current.is_file() and current!=DEMO and not current.is_relative_to(LIBRARY)
            and not any(path==current for path,_ in voices.values())):
        add(current.name,current)
    ordered = sorted(voices,key=lambda key:(not custom_voice(voices[key][0]),-voices[key][1],key.casefold()))
    return {key:voices[key][0] for key in ordered}

def paired_index(path,bindings):
    manual = bindings.get(str(path))
    if manual:
        return Path(manual)
    side = path.with_suffix('.index')
    # Only the managed folders opt into same-stem index matching. Imports
    # elsewhere still require the user to select an index explicitly.
    if (side in REMOTE or side in PACK_FILES or path.parent==ASSETS/'trained'
            or path.is_relative_to(LIBRARY)) and side.is_file() and not side.is_symlink():
        return side
    return None

class RVC:
    def __init__(self, path, report, method='自动', index=None, strength=0, *, shared=None):
        report('正在加载语音引擎，首次启动需要一点时间…')
        import torch
        ensure_engine(report)
        from infer.lib.infer_pack import models
        self.t = torch
        self.graphs = {}
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device=='cuda' else torch.float32
        if self.device=='cpu':
            torch.set_num_threads(min(6,os.cpu_count() or 1))
        report('正在检查音色模型…')
        ck = torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(ck,dict) or not {'weight','config'} <= ck.keys():
            raise ValueError('请选择导出的 RVC 推理模型，训练存档不能直接使用。')
        cfg = list(ck['config'])
        weights = ck['weight']
        cfg[-3] = weights['emb_g.weight'].shape[0]
        self.sr = models.sr2sr.get(cfg[-1], cfg[-1])
        self.has_pitch = bool(int(ck.get('f0',1)))
        self.v1 = ck.get('version','v1')=='v1'
        cls = 'SynthesizerTrnMs'+('256' if self.v1 else '768')+'NSFsid'
        gen = getattr(models,cls+('' if self.has_pitch else '_nono'))(*cfg,is_half=False)
        del gen.enc_q
        missing,extra = gen.load_state_dict(weights,strict=False)
        if missing:
            raise ValueError('音色缺少参数 '+missing[0]+'，请使用标准 RVC v1/v2 模型。')
        gen.eval()
        gen.dec.remove_weight_norm()
        gen.flow.remove_weight_norm()
        self.gen = gen.to(self.device)
        if self.device=='cuda':
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision('high')
        self.sid = torch.zeros(1,device=self.device,dtype=torch.long)
        # Only share compatible, read-only networks. The generator, speaker,
        # retrieval index and captured CUDA graphs belong to a single voice.
        self.encoder = self.predictor = None
        if shared and shared[0]==self.device:
            _,v1,encoder,predictor = shared
            if v1==self.v1:
                self.encoder = encoder
            if self.has_pitch:
                self.predictor = predictor
        if self.encoder is None:
            report('正在加载 HuBERT 语音特征…')
            self.encoder = load_encoder(self.device,self.dtype,self.v1)
        if self.has_pitch and self.predictor is None:
            self.predictor = pitch_predictor(self.device,method,report)
        self.set_index(index,strength,report)

    def set_index(self,index,strength,report,*,reuse=False):
        if not (index and strength):
            self.retriever = None
        elif reuse:
            self.retriever.strength = strength/100
        else:
            from retrieval import Retriever
            report('正在加载检索索引…')
            if index in REMOTE and digest(index)!=FILES[index][1]:
                raise ValueError('索引校验失败，请重新下载。')
            if index in PACK_FILES:
                PACK_FILES[index].verify(index)
            self.retriever = Retriever(index,256 if self.v1 else 768,strength)
        self.label = 'RVC '+('v1' if self.v1 else 'v2')+' · '+self.device.upper()
        self.label += ' · '+('固定音高' if not self.has_pitch else 'RMVPE' if self.predictor else '自相关')
        if self.retriever:
            self.label += f' · 索引 {strength}%'
        else:
            self.label += ' · 未匹配索引' if strength else ' · 索引关闭'

    def replay(self, key, fn, *inputs):
        # Capture fixed-size CUDA kernels during warmup, never the CPU index or
        # audio callbacks. Reuse buffers only for the current block size.
        t = self.t
        saved = self.graphs.get(key)
        if saved is False:
            return fn(*inputs)
        if not saved or saved[1][0].shape!=inputs[0].shape:
            try:
                stream = t.cuda.Stream()
                stream.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream):
                    buffers = tuple(x.clone() for x in inputs)
                    for _ in range(2):
                        fn(*buffers)
                t.cuda.current_stream().wait_stream(stream)
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph,stream=stream):
                    out = fn(*buffers)
                saved = self.graphs[key] = (graph,buffers,out)
            except RuntimeError:
                self.graphs[key] = False
                return fn(*inputs)
        graph,buffers,out = saved
        for buf,x in zip(buffers,inputs):
            buf.copy_(x)
        graph.replay()
        return out

    def convert(self, audio, shift, streaming=False):
        t = self.t
        n = len(audio)//160
        fast = streaming and self.device=='cuda'
        def frames(features):
            # Match 50 Hz HuBERT frames to the 100 Hz pitch track.
            z = features.repeat_interleave(2,dim=1)
            return t.cat([z,z[:,-1:].expand(-1,n-z.shape[1],-1)],1).float()

        with t.inference_mode():
            x = t.from_numpy(audio).reshape(1,-1).to(self.device,self.dtype)
            encode = lambda y:self.encoder(y).last_hidden_state
            feat = self.replay('encoder',encode,x) if fast else encode(x)
            if self.v1:
                feat = self.encoder.final_proj(feat)
            original = feat
            prediction = None
            if fast and self.predictor and self.retriever:
                # Copy features before queuing RMVPE. The CPU can search FAISS
                # while the GPU runs the pitch network on the same audio.
                query = self.retriever.query(feat)
                prediction = self.predictor.predict(audio,self.replay)
                feat = self.retriever.blend(feat,query)
            elif self.retriever:
                feat = self.retriever.blend(feat)
            feat = frames(feat)
            args = [feat,t.tensor([n],device=self.device)]
            if self.has_pitch:
                if fast and self.predictor:
                    hz = (self.predictor.decode(prediction,n) if prediction is not None
                          else self.predictor(audio,n,self.replay))
                    track = pitch_bins(hz,shift)
                else:
                    track = f0_track(audio,n,shift,self.predictor)
                args.extend(t.from_numpy(a).unsqueeze(0).to(self.device) for a in track)
                if self.retriever:
                    # Weaken retrieval on unvoiced consonants in feature space.
                    # No microphone waveform is mixed into the generated audio.
                    voiced = args[-1].unsqueeze(-1)>0
                    args[0] = t.where(voiced,feat,t.lerp(frames(original),feat,.33))
            # Use full context for the encoder and synthesize only the recent half.
            rate = t.tensor(.5) if streaming and self.has_pitch else None
            synth = lambda *a:self.gen.infer(*a,self.sid,rate=rate)[0][0,0]
            y = self.replay('decoder',synth,*args) if fast else synth(*args)
            out = y.float().cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError('推理输出异常，已停止发送。请更换音色。')
        return out

@lru_cache(maxsize=16)
def resample_filter(ratio,dtype):
    # Same Kaiser FIR as resample_poly, designed once per reduced rate pair.
    return signal.firwin(20*ratio+1,1/ratio,window=('kaiser',5.)).astype(dtype)

def resample_audio(x,source,target):
    if source==target:
        return x
    g = gcd(source,target)
    up,down = target//g,source//g
    return signal.resample_poly(x,up,down,window=resample_filter(max(up,down),x.dtype))

def mic_mono(data):
    if data.shape[1]==1:
        return data[:,0].copy()
    # Some USB devices carry the same signal with inverted polarity, or
    # only on one channel. Averaging can cancel the voice before inference.
    left,right = data[:,0],data[:,1]
    a,b = left@left,right@right
    if min(a,b)<.01*max(a,b):
        return (left if a>b else right).copy()
    if left@right < -.5*np.sqrt(a*b):
        return left.copy()
    return (left+right)*.5

class GateTooHigh(ValueError):
    """Offer a retry using the saved clip, without changing live settings."""
    def __init__(self,blocks,gate):
        rms = float(np.sqrt(np.mean(blocks*blocks,axis=1)).max())
        db = 20*np.log10(max(rms,1e-8))
        self.suggested = None
        if -74 <= db < gate:
            self.suggested = max(-74,int(np.floor(db))-5)
            msg = f'录音最响的一段为 {db:.1f} dB，低于门限 {gate} dB。可调至 {self.suggested} dB 后重听。'
        else:
            msg = '录音太轻或没有有效人声，请检查麦克风输入音量和噪声门限后再录。'
        super().__init__(msg)

class Changer:
    def __init__(self, model, rate, ms, effect, output_rate=None):
        self.model, self.rate, self.ms, self.effect = model, rate, ms, effect
        self.n = round(rate*ms/1000)
        self.output_rate = output_rate or rate
        self.output_n = round(self.output_rate*ms/1000)
        self.phase = 0.
        context,lookahead = {40:(800,40),80:(800,40),100:(1000,60),160:(1200,100)}.get(ms,(600,40))
        self.hist = np.zeros(16*(context+ms),'f')
        self.lookahead = round(lookahead*self.output_rate/1000)
        self.tail = np.zeros(round(.02*self.output_rate),'f')
        if model:
            self.highpass = signal.butter(4,48,'highpass',fs=16000,output='sos')
            self.filter_state = np.zeros((len(self.highpass),2))
            self.fade = np.sin(np.linspace(0,np.pi/2,len(self.tail)))**2
            self.fade_out = 1-self.fade
        else:
            self.samples = np.arange(self.n)
        self.delay = np.zeros(round(.04*rate)+4,'f')
        self.env = 0.
        self.count = 0

    def dsp(self,x,shift):
        sr = self.rate
        raw = np.r_[self.delay,x]
        self.delay = raw[-len(self.delay):]
        j = self.samples
        if shift:
            width = round(.04*sr)
            speed = (1-2**(shift/12))/width
            pos = (self.phase+j*speed)%1
            self.phase = (self.phase+len(x)*speed)%1
            y = np.zeros(len(x))
            for q in (pos,(pos+.5)%1):
                idx = len(self.delay)+j-2-q*width
                k = idx.astype(int)
                y += (raw[k]+(raw[k+1]-raw[k])*(idx-k))*np.sin(np.pi*q)**2
        else:
            y = x
        if self.effect=='机甲':
            y = y*(.35+.85*np.sin(2*np.pi*78*(self.count+j)/sr))
        self.count += len(x)
        return y

    def speech(self,x):
        x = resample_audio(x,self.rate,16000)
        x,self.filter_state = signal.sosfilt(self.highpass,x,zi=self.filter_state)
        return x.astype('f')

    def synthesize(self,x,shift,streaming):
        # Match training input levels while limiting amplification of quiet rooms.
        scale = min(6.,.86/max(.001,float(np.max(np.abs(x)))))
        return self.model.convert(x*scale,shift,streaming=streaming)

    def neural(self,x,shift):
        chunk = self.speech(x)
        self.hist[:-len(chunk)] = self.hist[len(chunk):]
        self.hist[-len(chunk):] = chunk
        if np.max(np.abs(self.hist[-len(chunk)-2400:])) < 1e-5:
            self.tail.fill(0)
            return np.zeros(self.output_n,'f')
        y = self.synthesize(self.hist,shift,True)
        y = resample_audio(y,self.model.sr,self.output_rate)
        # Keep future context for HuBERT, then align the overlap within 12 ms.
        blend = len(self.tail)
        end = len(y)-self.lookahead
        search = round(.012*self.output_rate)
        n = self.output_n
        y = y[end-n-blend-search:end]
        seg = y[:blend+search]
        corr = signal.correlate(seg,self.tail,mode='valid')
        energy = np.cumsum(np.r_[0.,seg*seg],dtype='float64')
        offset = np.argmax(corr/np.sqrt(np.maximum(1e-8,energy[blend:]-energy[:-blend])))
        block = y[offset:offset+n].copy()
        block[:blend] = block[:blend]*self.fade+self.tail*self.fade_out
        self.tail[:] = y[offset+n:offset+n+blend]
        return block

    def gated(self,x,gate):
        rms = np.sqrt(np.mean(x*x))
        target = 1. if rms >= 10**(gate/20) or gate <= -75 else self.env*.5**(self.ms/65)
        if target==self.env==1.:
            return x
        n = min(len(x),round(.005*self.rate)) if self.model and target>self.env else len(x)
        y = x*target
        y[:n] = x[:n]*np.linspace(self.env,target,n,dtype='f')
        self.env = target
        return y

    def preview(self,clip,params):
        pitch,gain,gate = params
        blocks = clip.reshape(-1,self.n)
        audio = np.concatenate([self.gated(x,gate) for x in blocks])
        x = self.speech(audio)
        if np.max(np.abs(x))<1e-5:
            raise GateTooHigh(blocks,gate)
        # Convert the entire utterance once. Context on both sides prevents
        # the encoder padding and the streaming delay from cutting off words.
        padded = np.pad(x,6400,mode='reflect')
        y = self.synthesize(padded,pitch,False)
        pad = self.model.sr*400//1000
        y = y[pad:pad+len(x)*self.model.sr//16000]
        if not len(y) or np.max(np.abs(y))<1e-6:
            raise ValueError('RVC 未生成有效声音，请检查音色或更换模型。')
        y = resample_audio(y,self.model.sr,self.output_rate)
        return np.clip(y*gain/100,-.97,.97).astype('f')

    def process(self,x,params):
        pitch, gain, gate = params
        x = self.gated(x,gate)
        y = self.neural(x,pitch) if self.model else self.dsp(x,pitch)
        return np.clip(y*gain/100,-.97,.97).astype('f')


# RVC-Project / Retrieval-based-Voice-Conversion-WebUI, tag 2.2.231006 (MIT).
SOURCE = 'https://raw.githubusercontent.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/2.2.231006/'
MODULES = {
    "LICENSE": "a6fc64f80168127a15ed986ca8deb0cdf20dbccc049f7606856e579c7d944f0b",
    "infer/lib/infer_pack/models.py": "d1e92aea71c59b9888463b1c470e62862c52284e4ea19f287c4e8957ba427956",
    "infer/lib/infer_pack/attentions.py": "770a477ed995440df888a208b1c86894751d3517b84497980589cf0b5b696df2",
    "infer/lib/infer_pack/modules.py": "987a82286358fe4ffd9ca80afc2450c1d0316dc9fd4c7f1e3d1594daae8040f7",
    "infer/lib/infer_pack/commons.py": "e42eccd8b7403847c2f7d4a122d46a2cdce2924d2538d54a3c897beb8cbf873f",
    "infer/lib/infer_pack/transforms.py": "b58aa9913ba5f3a8f31fd06195228dbb60f98dc661823e44884cb254a64c4bfc"
}

def ensure_engine(report):
    for remote,sha in MODULES.items():
        dst = HOME / ('infer/LICENSE' if remote=='LICENSE' else remote)
        if dst.is_file():
            src = dst.read_text(encoding='utf8')
        else:
            report('正在补齐 RVC 组件  '+dst.name)
            with urlopen(SOURCE+remote,timeout=20) as res:
                src = res.read(150000).decode('utf8')
        code = src.replace('\r\n','\n').rstrip()
        if hashlib.sha256(code.encode('utf8')).hexdigest()!=sha:
            raise ValueError('RVC 组件校验失败，未加载 '+str(dst))
        if not dst.exists():
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_text(code+'\n',encoding='utf8')



def devices():
    api = sd.query_hostapis()
    ds = sd.query_devices()
    rank = lambda d: next(
        (i for i, k in enumerate(('WASAPI', 'DirectSound', 'MME')) if k in api[d['hostapi']]['name']),
        3
    )
    out = []
    for side in ('input','output'):
        pool = [d for d in ds if d['max_'+side+'_channels']>0]
        pool = [d for d in pool if 'WDM-KS' not in api[d['hostapi']]['name']] or pool
        picked = {}
        for d in sorted(pool, key=rank):
            if d['index'] in (api[d['hostapi']]['default_input_device'],api[d['hostapi']]['default_output_device']) and 'MME' in api[d['hostapi']]['name'] and ('映射器' in d['name'] or 'Mapper' in d['name']):
                continue
            if d['name'].startswith(('主声音','Primary Sound','Microsoft 声音映射器','Microsoft Sound Mapper')):
                continue
            if len(d['name'])>=30 and any(n.startswith(d['name']) for n in picked):
                continue
            picked.setdefault(d['name'], d)
        out.append(picked)
    return out

def is_wire(n):
    return any(s in n.casefold() for s in ('cable input','cable-a input','cable-b input','voicemeeter input','virtual cable','vb-audio virtual'))

def device_choices(refresh=False):
    if refresh:
        # PortAudio caches endpoint IDs until reinitialization. Both UIs call
        # this on the initializing thread, only after all streams have closed.
        if getattr(sd, '_initialized', 1):
            sd._terminate()
        sd._initialize()
    ins,outs = devices()
    return dict(mic={k:d for k,d in ins.items() if not is_wire(k) and
                     'cable output' not in k.lower() and 'voicemeeter' not in k.lower()},
                speaker={k:d for k,d in outs.items() if not is_wire(k)},
                wire={k:d for k,d in outs.items() if is_wire(k) and '16ch' not in k.lower()})

def initial_choice(cfg,key,options):
    if cfg.get(key) in options:
        return cfg[key]
    if key in ('mic','speaker') and key in cfg:
        return ''
    prefer = dict(mic='UGREEN',speaker='High Definition Audio Device',wire='CABLE Input',speed='均衡')[key]
    return next((n for n in options if prefer in n),next(iter(options),''))

def refresh_devices(previous):
    try:
        choices = device_choices(refresh=True)
    except (sd.PortAudioError, OSError, RuntimeError) as exc:
        # A partial reset can assign an old ID to a different endpoint.
        return dict(mic={},speaker={},wire={}),dict(mic='',speaker='',wire=''),f'刷新失败，请重试。{exc}'
    selected = {}
    for key,options in choices.items():
        name = previous.get(key,'')
        # Never redirect a disconnected headset to the loudspeakers.
        if key=='wire' and not name:
            name = initial_choice(previous,key,options)
        selected[key] = name if name in options else ''
    return choices,selected,''

def peak(x):
    return min(100,max(0,100+40*np.log10(max(1e-6,float(np.max(np.abs(x)))))))

def file_version(path):
    info = path.stat()
    return info.st_mtime_ns,info.st_size,info.st_ino

class ModelKey(NamedTuple):
    path: Path
    voice: tuple
    hub: tuple
    method: str
    pitch: tuple | None
    index: Path | None
    index_version: tuple | None
    strength: int

def load_model(app,path):
    method = getattr(app,'method','自动')
    strength = getattr(app,'strength',40)
    index = paired_index(path,getattr(app,'bindings',{})) if strength else None
    if index and not index.is_file():
        raise ValueError('上次选用的索引已移动，请重新选择或关闭检索。')
    key = ModelKey(path,file_version(path),file_version(HUB),method,
                   file_version(PITCH_NET) if PITCH_NET.is_file() else None,
                   index,file_version(index) if index else None,strength)
    old,model = app.cache
    if old==key:
        return app.cache
    # There is only one audio worker. Unpublish the old key before changing
    # anything so a failed update can never be mistaken for the previous voice.
    app.cache = (None,None)
    app.warmed = None
    same_pitch = old and old.method==method and old.pitch==key.pitch
    if old and old.path==path and old.voice==key.voice and old.hub==key.hub:
        if not same_pitch and model.has_pitch:
            model.graphs.pop('pitch',None)
            model.predictor = pitch_predictor(model.device,method,app.report)
        reuse = old.index==index and old.index_version==key.index_version
        if not reuse:
            model.retriever = None
        model.set_index(index,strength,app.report,reuse=reuse)
    else:
        shared = None
        if old and old.hub==key.hub:
            shared = (model.device,model.v1,model.encoder,model.predictor if same_pitch else None)
        del model
        if digest(HUB)!=FILES[HUB][1]:
            raise ValueError('基础模型无效。请将 models 中的 pytorch_model.bin 移出，重新导入。')
        if path in FILES and digest(path)!=FILES[path][1]:
            raise ValueError('音色校验失败，请重新下载。')
        if path in PACK_FILES:
            PACK_FILES[path].verify(path)
        model = RVC(path,app.report,method,index,strength,shared=shared)
    app.cache = (key,model)
    return app.cache

def prepare_model(app,path):
    for p in ([HUB,DEMO] if path==DEMO else [HUB]):
        fetch(p,app.report,app.stop)
        if app.stop.is_set():
            return
    key,model = load_model(app,path)
    app.report('正在用合成音测试变声，不会打开麦克风…')
    changer = Changer(model,48000,100,'RVC')
    probe = (.1*np.sin(2*np.pi*180*np.arange(changer.n)/48000)).astype('f')
    for _ in range(3):
        if app.stop.is_set():
            return
        y = changer.process(probe,(0,90,-56))
        if y.shape!=probe.shape or not np.isfinite(y).all():
            raise ValueError('RVC 流式推理输出异常，请检查模型。')
    if not np.any(y):
        raise ValueError('RVC 测试未检测到输出，请检查音色。')
    app.warmed = (key,100,48000)
    app.events.put(('ready',(path,model.label)))

def run_audio(app, mic, dest, effect, path, ms, preview, *, replay=False, monitor=False):
    stop,report = app.stop,app.report
    if (monitor or preview) and is_wire(dest['name']):
        raise ValueError('请为试听选择耳机，不能选择虚拟声卡。')
    if not (monitor or preview) and not is_wire(dest['name']):
        raise ValueError('未检测到虚拟声卡，已取消发送。')
    if replay and (not preview or app.clip is None):
        raise ValueError('请先录制一次试听。')
    model = None
    if effect=='RVC':
        if not path.is_file():
            if path!=DEMO or not imported(DEMO,report,stop):
                raise ValueError('请先导入 RVC 音色，或点击「下载示例」。')
        if not HUB.is_file():
            fetch(HUB,report,stop)
        if stop.is_set():
            return
        key,model = load_model(app,path)
    if stop.is_set():
        return
    rate = app.clip[0] if replay else int(mic['default_samplerate'])
    dest_rate = int(dest['default_samplerate'])
    if not model:
        ms = 20
    if rate*ms%1000 or dest_rate*ms%1000:
        raise ValueError('请把设备采样率设为 48000 Hz 或 44100 Hz。')
    changer = Changer(model,rate,ms,effect,dest_rate)
    if model and not preview and getattr(app,'warmed',None)!=(key,ms,rate):
        report('正在预热 '+model.label+' …')
        probe = .05*np.sin(2*np.pi*200*np.arange(changer.n)/rate)
        for _ in range(2):
            if stop.is_set():
                return
            changer.process(probe.astype('f'),(0,90,-75))
        changer = Changer(model,rate,ms,effect,dest_rate)
        app.warmed = (key,ms,rate)
    if stop.is_set():
        return
    frames = dest_rate*ms//1000
    channels = min(2,dest['max_output_channels'])
    if not replay:
        input_args = dict(device=mic['index'],samplerate=rate,channels=min(2,mic['max_input_channels']),
                          blocksize=changer.n,dtype='float32',latency='low')
    output_args = dict(device=dest['index'],samplerate=dest_rate,channels=channels,
                       blocksize=frames,dtype='float32',latency='low')
    from contextlib import ExitStack
    def open_stream(cls, dev, base_args, is_input=True, skip=(), **extra):
        api = sd.query_hostapis()
        ds = sd.query_devices()
        rank = lambda d: next(
            (i for i, k in enumerate(('WASAPI', 'DirectSound', 'MME')) if k in api[d['hostapi']]['name']),
            3
        )
        cap = 'max_' + ('input' if is_input else 'output') + '_channels'
        alts = [d for d in ds if d['name'] == dev['name'] and d[cap] > 0
                and 'WDM-KS' not in api[d['hostapi']]['name']]
        cands = [dev] + [d for d in sorted(alts, key=rank) if d['index'] != dev['index']]
        last_err = None
        for d in cands:
            if d['index'] in skip:
                continue
            ch_list = [min(base_args['channels'], d[cap])]
            if is_input and 1 not in ch_list:
                ch_list.append(1)
            for ch in ch_list:
                for lat in (base_args.get('latency'), None):
                    kw = {**base_args, **extra, 'device': d['index'], 'channels': ch}
                    if lat is None:
                        kw.pop('latency', None)
                    else:
                        kw['latency'] = lat
                    stack = ExitStack()
                    try:
                        stream = cls(**kw)
                        try:
                            opened = stack.enter_context(stream)
                        except Exception:
                            stream.close()
                            raise
                        stack.stream = opened
                        stack.index = d['index']
                        return stack
                    except sd.PortAudioError as e:
                        last_err = e
        if last_err:
            raise RuntimeError(f'无法打开「{dev["name"]}」，请点击「刷新设备」后重新选择。{last_err}') from last_err
        raise RuntimeError('同一麦克风的可用接口都没有响应，请检查连接和权限，点击「刷新设备」后重试。')
    def render(x):
        start = perf_counter()
        y = changer.process(x,app.params)
        if not model and rate!=dest_rate:
            # Resampling can overshoot the limiter on transients.
            y = signal.resample(y,frames).clip(-.97,.97)
        if monitor:
            y = np.clip(y*.25,-.23,.23)
        app.levels = (peak(x),peak(y),(perf_counter()-start)*1000)
        return np.repeat(y[:,None],channels,axis=1).astype('f',copy=False)
    if preview and not replay:
        chunks = []
        with open_stream(sd.InputStream,mic,input_args,True) as stack:
            rec = stack.stream
            for i in range(4000//ms):
                if stop.is_set():
                    return
                if i*ms%400<ms:
                    report('请说话    %.1f 秒后结束录音  ·  仅保存在内存中'%(4-i*ms/1000))
                data,_ = rec.read(changer.n)
                x = mic_mono(data)
                app.levels = (peak(x),0,0)
                chunks.append(x)
        if max(np.max(np.abs(x)) for x in chunks)<.0002:
            raise ValueError(f'「{mic["name"]}」未收到声音，请检查静音键、权限，或刷新后选择其他麦克风。')
        app.clip = (rate,np.concatenate(chunks))
    label = f'{path.stem} · {model.label}' if model else effect
    if preview:
        if stop.is_set():
            return
        report('正在处理试听 · '+label)
        clip = app.clip[1]
        if model:
            start = perf_counter()
            params = app.params
            y = changer.preview(clip,params)
            app.levels = (peak(clip),peak(y),(perf_counter()-start)*1000)
            audio = np.repeat(y.reshape(-1,frames,1),channels,axis=2)
            if model.has_pitch:
                label += f' · {params[0]:+d} 半音'
        else:
            audio = []
            for x in clip.reshape(-1,changer.n):
                if stop.is_set():
                    return
                audio.append(render(x))
        if stop.is_set():
            return
        report('本机回放 · '+label+' · 未发送到 YY')
        with open_stream(sd.OutputStream,dest,output_args,False) as stack:
            player = stack.stream
            for data in audio:
                if stop.is_set():
                    return
                app.levels = (0,peak(data),0)
                player.write(data)
        report('试听完成 · '+label+'。可换音色后重听。')
        return
    # PortAudio callbacks perform bounded buffering only. Run inference on the worker.
    incoming, outgoing = queue.Queue(2),queue.Queue(3)
    dropped = [0]
    def push(q,x):
        try:
            q.put_nowait(x)
        except queue.Full:
            dropped[0]+=1
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(x)
    def capture(data,n,t,status):
        if status:
            dropped[0]+=1
        push(incoming,(app.mute_epoch, data.copy()))
    def play(data,n,t,status):
        try:
            epoch,y = outgoing.get_nowait()
            data[:] = 0 if stop.is_set() or app.muted or epoch!=app.mute_epoch else y
        except queue.Empty:
            dropped[0]+=1
            data.fill(0)
    failed = set()
    while not stop.is_set():
        last_epoch = app.mute_epoch
        with ExitStack() as streams:
            capture_stack = streams.enter_context(open_stream(sd.InputStream,mic,input_args,True,failed,callback=capture))
            rec = capture_stack.stream
            player = streams.enter_context(open_stream(sd.OutputStream,dest,output_args,False,callback=play)).stream
            route = label+(' · 正在耳机监听，音量为输出的 25%，未发送到 YY。' if monitor
                           else ' · 正在发送到 '+dest['name'])
            report(route)
            timer = received = audible = perf_counter()
            quiet = False
            dropped[0] = 0
            while not stop.is_set():
                try:
                    epoch,x = incoming.get(timeout=.15)
                    received = perf_counter()
                except queue.Empty:
                    if stop.is_set():
                        break
                    if rec.active and perf_counter()-received < 2.5:
                        continue
                    failed.add(capture_stack.index)
                    report('麦克风无响应，正在切换同一设备的音频接口…')
                    break
                if not player.active:
                    raise RuntimeError('音频输出设备已断开，请重新连接后点击「刷新设备」。')
                if epoch!=app.mute_epoch or app.muted:
                    audible = received
                    app.levels = (0,0,0)
                    push(outgoing,(epoch,np.zeros((frames,channels),'f')))
                    continue
                if epoch!=last_epoch:
                    changer = Changer(model,rate,ms,effect,dest_rate)
                    last_epoch = epoch
                mono = mic_mono(x)
                if np.max(np.abs(mono))>=.0002:
                    audible = received
                    if quiet:
                        report(route)
                        quiet = False
                elif not quiet and received-audible>3:
                    report(f'「{mic["name"]}」未收到声音。请检查静音键，或停止后刷新并选择麦克风。')
                    quiet = True
                y = render(mono)
                push(outgoing,(epoch,y))
                if perf_counter()-timer>3:
                    if dropped[0]>3 and not quiet:
                        report('声音可能断续，请停止后改用「稳定」或关闭占用显卡的软件。')
                    dropped[0] = 0
                    timer = perf_counter()
            player.abort()
        if not stop.is_set():
            incoming, outgoing = queue.Queue(2),queue.Queue(3)
            changer = Changer(model,rate,ms,effect,dest_rate)


BG, CARD, FG, SUB, ACC = '#101421','#1a2032','#f4f7ff','#a7b5ce','#ff925b'
FONT = 'Microsoft YaHei UI'
PRESETS = {'明亮':4, '低沉':-4, '机甲':-2, '原声':0, 'RVC':0}
SPEED = {'极速':40,'低延迟':80,'均衡':100,'稳定':160}

class Studio:
    def __init__(self,root):
        self.root = root
        root.title('SANZO-RVC-Live   ·   YY 实时变声器')
        root.configure(bg=BG)
        root.resizable(True,True)
        if root.winfo_screenheight() < 820:
            root.tk.call('tk','scaling',1.13)
        self.stop = threading.Event()
        self.events = queue.SimpleQueue()
        self.levels = (0,0,0)
        self.busy = self.muted = False
        self.mute_epoch = 0
        self.clip = None
        self.cache = (None,None)
        self.controls = []
        devices_by_type = device_choices()
        self.inputs,self.speakers,self.wires = (devices_by_type[k] for k in ('mic','speaker','wire'))
        try:
            cfg = json.loads(PREF.read_text(encoding='utf8'))
        except (ValueError,OSError):
            cfg = {}
        self.path = Path(cfg.get('path',str(DEMO)))
        self.method = cfg.get('method','自动')
        self.strength = cfg.get('strength',40)
        self.bindings = cfg.get('bindings',{})
        self.effect = cfg.get('effect','RVC' if self.path.is_file() else '明亮')
        if self.effect not in PRESETS:
            self.effect = '明亮'
        self.choice = {}
        self.combos = {}
        self.vars = {}
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TCombobox',padding=6,foreground=FG,background='#303951',fieldbackground='#242e46',
                        borderwidth=0,arrowcolor=ACC,bordercolor='#303951',lightcolor='#303951',darkcolor='#303951')
        style.map('TCombobox',fieldbackground=[('readonly','#242e46')],foreground=[('readonly',FG)],
                  selectbackground=[('readonly','#242e46')],selectforeground=[('readonly',FG)])
        style.configure('Meter.Horizontal.TProgressbar',background=ACC,troughcolor='#303951',borderwidth=0,thickness=6)
        root.option_add('*TCombobox*Listbox.font', (FONT,10))
        def frame(parent,bg=BG,**pack):
            w = tk.Frame(parent,bg=bg)
            w.pack(**pack)
            return w
        def txt(parent,s,size=10,color=FG,bold=False,**pack):
            w = tk.Label(parent,text=s,bg=parent['bg'],fg=color,font=(FONT,size,'bold' if bold else 'normal'),anchor='w')
            w.pack(**pack)
            return w
        def btn(parent,s,fn,primary=False,lock=True,**pack):
            w = tk.Button(parent,text=s,command=fn,font=(FONT,10,'bold'),cursor='hand2',bd=0,relief='flat',
                          padx=13,pady=7,bg=ACC if primary else '#303951',fg=BG if primary else FG,
                          activebackground='#ffbb92',activeforeground=BG,disabledforeground='#7888a4')
            w.pack(**pack)
            if lock:
                self.controls.append((w,'normal'))
            return w
        def combo(parent,key,names,width=29):
            opts = list(names)
            var = self.choice[key] = tk.StringVar(value=initial_choice(cfg,key,opts))
            w = self.combos[key] = ttk.Combobox(parent,width=width,textvariable=var,state='readonly',values=opts,font=(FONT,10))
            w.pack(fill='x',pady=(3,9))
            w.bind('<MouseWheel>',lambda e:'break')
            self.controls.append((w,'readonly'))
        box = frame(root,padx=20,pady=15,fill='both')
        top = frame(box,fill='x',pady=3)
        txt(top,'SANZO',17,ACC,True,side='left')
        txt(top,'   实时变声器    /    YY 语音',11,SUB,side='left')
        btn(top,'打开 YY',self.open_yy,lock=False,side='right')
        btn(top,'接入指南',self.guide,lock=False,side='right',padx=8)
        bar = frame(box,CARD,fill='x',pady=10)
        inner = frame(bar,CARD,fill='x',padx=15,pady=12)
        txt(inner,'选择声音',11,FG,True,anchor='w')
        buttons = frame(inner,CARD,fill='x',pady=8)
        self.tabs = {}
        for name in PRESETS:
            self.tabs[name] = btn(buttons,'RVC 音色' if name=='RVC' else name,
                                  lambda k=name:self.select(k),side='left',expand=True,fill='x',padx=3)
        line = frame(inner,CARD,fill='x')
        btn(line,'导入音色',self.pick,side='right')
        btn(line,'下载示例',self.download,side='right',padx=7)
        btn(line,'导入 HuBERT',self.pick_hubert,side='right')
        btn(line,'音色库',self.library,side='right',padx=(0,7))
        self.model_name = txt(line,'',10,SUB,side='left')
        middle = frame(box,fill='x')
        left = frame(middle,CARD,side='left',fill='both',expand=True,padx=(0,5))
        pane = frame(left,CARD,fill='both',padx=15,pady=12)
        line = frame(pane,CARD,fill='x')
        txt(line,'音频设备',11,FG,True,side='left')
        btn(line,'刷新设备',self.refresh,side='right')
        for title,key in [('麦克风','mic'),('试听耳机 / 扬声器','speaker'),('发送到 YY','wire')]:
            txt(pane,title,9,SUB,anchor='w')
            combo(pane,key,devices_by_type[key])
        self.driver = btn(pane,'未检测到虚拟声卡  ·  安装 VB-CABLE',self.install_driver,fill='x',pady=(4,6))
        right = frame(middle,CARD,side='left',fill='both',expand=True,padx=(5,0))
        pane = frame(right,CARD,fill='both',padx=15,pady=12)
        line = frame(pane,CARD,fill='x')
        txt(line,'声音调节',11,FG,True,side='left')
        btn(line,'重置',self.reset,lock=False,side='right')
        for title,key,lo,hi,default,unit in [('音高','pitch',-12,12,PRESETS[self.effect],' 半音'),('音量','gain',0,180,90,' %'),('噪声门限','gate',-75,-20,-56,' dB')]:
            row = frame(pane,CARD,fill='x',pady=(4,0))
            txt(row,title,9,SUB,side='left')
            lab = txt(row,'',9,ACC,side='right')
            var = self.vars[key] = tk.IntVar(value=cfg.get(key,default))
            def update(*args,v=var,l=lab,u=unit):
                l.configure(text=str(v.get())+u if v.get()!=-75 else '关闭')
                self.params = tuple(z.get() for z in self.vars.values())
            var.trace_add('write',update)
            update()
            tk.Scale(pane,variable=var,from_=lo,to=hi,orient='horizontal',showvalue=False,bg=CARD,
                     troughcolor='#344461',highlightthickness=0,bd=0,width=10,sliderlength=15,
                     activebackground=ACC,foreground=ACC,sliderrelief='flat').pack(fill='x',pady=2)
        txt(pane,'RVC 处理模式',9,SUB,anchor='w',pady=(6,0))
        combo(pane,'speed',SPEED,25)
        # A visible thumb on dark backgrounds.
        for child in pane.winfo_children():
            if isinstance(child,tk.Scale):
                child.configure(bg='#689eff')
        meters = frame(box,fill='x',pady=(13,4))
        self.meters = []
        for name in ('输入','输出'):
            txt(meters,name,9,SUB,side='left')
            meter = ttk.Progressbar(meters,style='Meter.Horizontal.TProgressbar',length=145)
            meter.pack(side='left',padx=(6,16),fill='x',expand=True)
            self.meters.append(meter)
        self.cost = txt(meters,'处理  — ms',9,SUB,side='right')
        self.status = txt(box,'',10,ACC,fill='x',pady=(4,9))
        self.status.configure(wraplength=620,justify='left',height=2)
        bottom = frame(box,fill='x')
        self.preview = btn(bottom,'录 4 秒试听',lambda:self.start(True),side='left',fill='x',expand=True)
        self.replay = btn(bottom,'重听',lambda:self.start(True,replay=True),side='left',padx=5)
        self.monitor = btn(bottom,'耳机监听',lambda:self.start(False,monitor=True),side='left')
        self.live = btn(bottom,'开始变声 → YY',lambda:self.start(False),True,side='left',fill='x',expand=True,padx=8)
        self.mute = btn(bottom,'静音',self.toggle_mute,lock=False,side='left',padx=(0,8))
        self.cancel = btn(bottom,'停止  Esc',self.halt,lock=False,side='left')
        self.select(self.effect,False)
        for k in ('mic','speaker','wire'):
            self.combos[k].bind('<<ComboboxSelected>>',lambda e:self.lock(False))
        self.lock(False)
        if not self.wires:
            self.status.config(text='可以先试听。安装 VB-CABLE 后请点击「刷新设备」。')
        if not self.choice['mic'].get() or not self.choice['speaker'].get():
            self.status.config(text='请连接麦克风和耳机，点击「刷新设备」后选择。')
        root.bind('<Escape>',lambda e:self.halt())
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(60,self.poll)

    def select(self,name,adjust=True):
        self.effect = name
        for k,b in self.tabs.items():
            b.configure(bg=ACC if k==name else '#303951',fg=BG if k==name else FG)
        if adjust:
            self.vars['pitch'].set(PRESETS[name])
        self.model_name.config(text=('RVC  ·  '+self.path.name[:26] if self.path.is_file() else 'RVC  ·  尚未导入音色'))
        msg = '本地音效  ·  戴上耳机，先听听自己的声音。'
        if name=='RVC':
            msg = '首次使用会下载 HuBERT（约 189 MB）。' if not HUB.exists() else '已选择 RVC 音色，建议先试听。'
            if not self.path.is_file():
                msg = '请导入自己的 .pth 音色，或下载示例和 HuBERT（约 247 MB）。'
        if name=='原声':
            msg = '原声模式会传出自己的声音。'
        self.status.config(text=msg)

    def reset(self):
        for k,v in zip(self.vars,(PRESETS[self.effect],90,-56)):
            self.vars[k].set(v)

    def pick(self):
        p = filedialog.askopenfilename(title='选择可信的 RVC 推理模型',filetypes=[('RVC 音色','*.pth *.pt')])
        if p:
            self.path = Path(p)
            self.select('RVC',self.effect!='RVC')

    def library(self):
        win = tk.Toplevel(self.root,bg=CARD,padx=14,pady=12)
        win.title('本地音色库')
        win.transient(self.root)
        info = tk.Label(win,font=(FONT,10),bg=CARD,fg=FG,anchor='w')
        info.pack(fill='x',pady=(0,8))
        panel = tk.Frame(win,bg=CARD)
        panel.pack(fill='both',expand=True)
        scroll = ttk.Scrollbar(panel)
        scroll.pack(side='right',fill='y')
        entries = tk.Listbox(panel,width=56,height=13,font=(FONT,10),bg=BG,fg=FG,bd=0,
                             selectbackground='#37629f',exportselection=False,yscrollcommand=scroll.set)
        entries.pack(fill='both',expand=True)
        scroll.configure(command=entries.yview)
        paths = []
        def scan():
            paths.clear()
            entries.delete(0,'end')
            for version,path in local_voices(self.path,ASSETS/'trained').items():
                paths.append(path)
                source = '自行添加 · ' if custom_voice(path) else ''
                index = paired_index(path,self.bindings)
                entries.insert('end',source+version+(' · 有索引' if index and index.is_file() else ''))
                if path==self.path:
                    entries.selection_set(len(paths)-1)
            info.config(text=f'共 {len(paths)} 个音色 · 请仅选用可信的模型及同名索引')
        def choose(event=None):
            if not entries.curselection():
                return
            path = paths[entries.curselection()[0]]
            if not path.is_file():
                scan()
                info.config(text='音色已移动或删除，已刷新列表。')
                return
            self.path = path
            self.select('RVC',self.effect!='RVC')
            self.save()
            win.destroy()
        entries.bind('<Double-Button-1>',choose)
        entries.bind('<Return>',choose)
        win.bind('<Escape>',lambda e:win.destroy())
        ttk.Button(win,text='刷新音色',command=scan).pack(side='left',pady=(10,0))
        ttk.Button(win,text='选用',command=choose).pack(side='right',pady=(10,0))
        scan()
        win.grab_set()

    def pick_hubert(self):
        source = filedialog.askopenfilename(title='选择基础模型 pytorch_model.bin',filetypes=[('HuBERT','*.bin')])
        if not source:
            return
        def work():
            import shutil
            self.report('正在校验 HuBERT 基础模型…')
            if digest(Path(source)) != FILES[HUB][1]:
                raise ValueError('所选的基础模型与 RVC 版本不匹配，或下载不完整。')
            if not HUB.exists():
                temp = HUB.with_suffix('.importing')
                shutil.copyfile(source,temp)
                if digest(temp) != FILES[HUB][1]:
                    raise ValueError('复制基础模型失败，请重试。')
                temp.rename(HUB)
            elif digest(HUB) != FILES[HUB][1]:
                raise ValueError('请先将 models 中原有的 pytorch_model.bin 移出，然后再试。')
            self.report('HuBERT 已就绪，可导入自己的音色并试听。')
        self.task(work)

    def install_driver(self):
        if not verified_installer():
            if messagebox.askyesno('安装虚拟声卡','本地安装包缺失或校验不通过。打开 VB-Audio 官网下载 Windows 版 VB-CABLE 吗？\n\n请解压后以管理员身份运行 VBCABLE_Setup_x64.exe。'):
                webbrowser.open(CABLE)
            return
        if messagebox.askyesno('安装 VB-CABLE','是否打开已校验的 VB-CABLE 安装器？\n\n在 Windows 提示中确认，点击 Install Driver。等模型下载完成后，保存工作并手动重启电脑。\n\n如果已经安装、尚未重启，请选「否」。跳过安装也可以试听。'):
            try:
                os.startfile(str(INSTALLER),'runas',cwd=str(INSTALLER.parent))
            except OSError as err:
                if getattr(err,'winerror',0)!=1223:
                    messagebox.showwarning('安装器未启动',f'请打开下面的目录，右键 VBCABLE_Setup_x64.exe，选择「以管理员身份运行」。\n\n{INSTALLER.parent}\n\n{err}')

    def setup(self):
        if not self.wires:
            self.install_driver()
        self.download(self.path if self.path.is_file() else DEMO)

    def guide(self):
        messagebox.showinfo('连接到 YY 语音',
                '1. 未检测到虚拟声卡时，点「安装 VB-CABLE」，按提示安装并手动重启电脑。\n\n'
                '2. 这里的麦克风选择真实设备。发送到 YY 选择 CABLE Input。\n\n'
                '3. 在 YY 音频设置中，麦克风选择 CABLE Output，扬声器保持耳机。先用 YY 试麦确认。\n\n'
                '4. 点击「开始变声」。停止或静音只控制本程序，YY 如果选了真实麦克风仍会传出原声。')

    def open_yy(self):
        if YY.is_file():
            os.startfile(str(YY))
        else:
            messagebox.showinfo('打开 YY','没有找到 YY.exe，请从桌面打开 YY。')

    def save(self):
        cfg = {k:v.get() for k,v in {**self.choice,**self.vars}.items()}
        cfg.update(effect=self.effect,path=str(self.path),method=self.method,
                   strength=self.strength,bindings=self.bindings)
        PREF.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')

    def refresh(self):
        if self.busy:
            return
        previous = {k:v.get() for k,v in self.choice.items()}
        self.status.config(text='正在刷新音频设备…')
        self.root.update_idletasks()
        choices,selected,error = refresh_devices(previous)
        self.inputs,self.speakers,self.wires = (choices[k] for k in ('mic','speaker','wire'))
        for k,options in choices.items():
            self.combos[k].configure(values=list(options))
            self.choice[k].set(selected[k])
        self.lock(False)
        self.status.config(text=error or '设备已刷新，请确认麦克风和试听耳机。')

    def lock(self,active,live=False):
        self.busy = active
        for w,state in self.controls:
            w.configure(state='disabled' if active else state)
        if self.wires:
            self.driver.pack_forget()
            self.combos['wire'].pack(fill='x',pady=(3,9))
        else:
            self.combos['wire'].pack_forget()
            self.driver.pack(fill='x',pady=(4,6))
        mic,speaker,wire = (self.choice[k].get() for k in ('mic','speaker','wire'))
        self.live.configure(bg=ACC if mic and wire else '#303951')
        if not mic or not wire:
            self.live.configure(state='disabled')
        if not mic or not speaker:
            self.preview.configure(state='disabled')
            self.monitor.configure(state='disabled')
        if self.clip is None or not speaker:
            self.replay.configure(state='disabled')
        self.mute.configure(state='normal' if live else 'disabled',text='静音')
        self.cancel.configure(state='normal' if active else 'disabled')

    def report(self,s):
        self.events.put(('msg',s))

    def task(self,fn,live=False):
        if self.busy:
            return
        self.stop.clear()
        self.muted = False
        self.lock(True,live)
        self.status.config(text='正在准备…')
        def worker():
            try:
                fn()
            except Exception as e:
                try:
                    (HOME/'voice-error.log').write_text(traceback.format_exc(),encoding='utf8')
                except OSError:
                    pass
                if not self.stop.is_set():
                    self.events.put(('download_error' if isinstance(e,DownloadError) else 'error',str(e)))
            finally:
                self.events.put(('done',None))
        threading.Thread(target=worker,daemon=True).start()

    def download(self,path=DEMO):
        self.task(lambda:prepare_model(self,path))

    def start(self,preview,*,replay=False,monitor=False):
        try:
            mic = None if replay else self.inputs[self.choice['mic'].get()]
            dest = self.speakers[self.choice['speaker'].get()] if preview or monitor else self.wires[self.choice['wire'].get()]
        except KeyError:
            return messagebox.showwarning('设备未连接','请连接后点击「刷新设备」并重新选择。')
        if monitor and not messagebox.askyesno('请先戴好耳机',
                '监听设备为 '+dest['name']+'。\n\n请确认已连接耳机并调低音量。外放可能会产生啸叫。\n\n开始本机实时监听吗？',default='no'):
            return
        if not preview and not monitor and self.effect=='原声' and not messagebox.askyesno('确认输出','当前选择了原声，继续发送吗？'):
            return
        ms = SPEED[self.choice['speed'].get()]
        self.save()
        self.task(lambda:run_audio(self,mic,dest,self.effect,self.path,ms,preview,replay=replay,monitor=monitor),not preview)

    def toggle_mute(self):
        self.mute_epoch += 1
        self.muted = not self.muted
        self.mute.configure(text='恢复声音' if self.muted else '静音')

    def halt(self):
        if self.busy:
            self.stop.set()
            self.status.config(text='正在停止…')

    def close(self):
        self.stop.set()
        try:
            self.save()
        finally:
            self.root.destroy()

    def poll(self):
        while not self.events.empty():
            kind,item = self.events.get()
            if kind=='done':
                self.lock(False)
                self.levels = (0,0,0)
                if self.stop.is_set():
                    self.status.config(text='已停止，麦克风已释放。')
            elif kind=='ready' and not self.stop.is_set():
                self.path,label = item
                self.select('RVC',self.effect!='RVC')
                self.save()
                tip = '请先录 4 秒试听。' if self.wires else '可先试听。安装虚拟声卡后请重启电脑。'
                self.status.config(text=label+'  ·  合成音测试通过。'+tip)
            elif kind=='download_error':
                self.status.config(text='下载未完成。可继续用本地音效，或点击「下载示例」重试。')
                if messagebox.askyesno('模型下载未完成',item+'\n\n要打开使用说明，查看备用下载链接吗？下载后重新运行「一键配置」，会自动校验本地文件。'):
                    os.startfile(str(HOME/'使用说明.txt'))
            elif kind=='error':
                self.status.config(text='操作未完成。请查看 voice-error.log')
                messagebox.showerror('操作未完成',item[:360])
            elif not self.stop.is_set():
                self.status.config(text=item)
        a,b,ms = self.levels
        self.meters[0]['value'] = a
        self.meters[1]['value'] = 0 if self.muted else b
        self.cost.config(text='已静音' if self.busy and self.muted else ('处理 %.1f ms'%ms if ms else '处理  — ms'))
        self.root.after(70,self.poll)

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:
        ensure_engine(print)
        from infer.lib.infer_pack import models
        x = (.2*np.sin(2*np.pi*180*np.arange(16000)/16000)).astype('f')
        for shift in [-12,0,12]:
            notes,hz = f0_track(x,100,shift)
            assert abs(np.median(hz)-180*2**(shift/12))<2
        probe = (.2*np.sin(2*np.pi*180*np.arange(9600)/48000)).astype('f')
        for k,shift in PRESETS.items():
            if k!='RVC':
                changer = Changer(None,48000,20,k)
                # The two delay lines need 40 ms of input before both are populated.
                y = np.concatenate([changer.process(b,(shift,90,-55)) for b in probe.reshape(-1,960)])
                assert y.shape==probe.shape and np.isfinite(y).all()
                assert .04 < np.max(np.abs(y[1920:])) <= .971
                assert not changer.process(probe[:960],(shift,0,-55)).any()
        print('DSP / F0 OK',devices()[0].keys())
        if HUB.exists() and DEMO.exists():
            ai = RVC(DEMO,print)
            audio = ai.convert(x[:11200],0)
            assert len(audio)==ai.sr*7//10 and np.isfinite(audio).all()
            print(ai.label,'OK')
    else:
        root = tk.Tk()
        app = Studio(root)
        if '--setup' in sys.argv:
            root.after(200,app.setup)
        root.mainloop()
