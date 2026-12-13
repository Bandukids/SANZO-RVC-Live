"""Single-speaker RVC v2 adaptation, with a local manifest of recording references."""
from pathlib import Path
import json, math, re, uuid, random, time, os
import numpy as np
import soundfile as sf
import voice_studio as v

MANIFEST = v.HOME/'recordings.json'
OUTPUT = v.ASSETS/'trained'

class Recordings:
    def __init__(self,path=MANIFEST):
        self.path = path
        self.items = json.loads(path.read_text('utf8')) if path.exists() else []

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.items,ensure_ascii=False,indent=2),'utf8')
        tmp.replace(self.path)

    def add(self,paths):
        skipped=[]
        seen={Path(row['path']) for row in self.items}
        for file in paths:
            p=Path(file).resolve()
            try:
                if p in seen or p.suffix.lower() not in ('.wav','.flac','.mp3','.ogg'):
                    raise ValueError
                info=sf.info(str(p))
                if info.duration<1 or info.samplerate<8000 or info.channels>8:
                    raise ValueError
                self.items.append(dict(path=str(p),seconds=round(info.duration,2),
                                       id=uuid.uuid4().hex,stamp=p.stat().st_mtime_ns))
                seen.add(p)
            except (ValueError,OSError,RuntimeError):
                skipped.append(p.name)
        self.save()
        return skipped

    def remove(self,uid):
        self.items=[r for r in self.items if r['id']!=uid]
        self.save()

    def public(self):
        rows=[]
        for r in self.items:
            p=Path(r['path'])
            try:
                ok=p.is_file() and p.stat().st_mtime_ns==r['stamp']
            except OSError:
                ok=False
            rows.append(dict(id=r['id'],name=p.name,seconds=r['seconds'],ok=ok))
        return rows

class Cancelled(Exception):
    pass

def samples(paths,stop,predictor=None):
    for path in paths:
        with sf.SoundFile(str(path)) as src:
            sr=src.samplerate
            g=math.gcd(48000,sr)
            for buf in src.blocks(blocksize=sr*2,dtype='float32',always_2d=True):
                if stop.is_set():
                    raise Cancelled
                if len(buf)<sr//2:
                    continue
                x=buf.mean(axis=1)
                x-=x.mean()
                if not np.isfinite(x).all() or np.mean(x*x)<1e-6:
                    continue
                x=v.signal.resample_poly(x,48000//g,sr//g)
                x=x[:len(x)//480*480]
                x*=min(6.,.86/max(.001,float(abs(x).max())))
                x16=v.signal.resample_poly(x,1,3)
                pitch,hz=v.f0_track(x16,len(x)//480,0,predictor)
                voiced=np.flatnonzero(hz>0)
                if len(voiced)>=8:
                    yield x,x16,pitch,hz,voiced

def train(paths,name,steps,report,stop,output=OUTPUT):
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise RuntimeError('简易训练需要 NVIDIA 显卡和 CUDA。')
    if not all(p.is_file() and v.digest(p)==v.FILES[p][1] for p in (v.HUB,v.DEMO)):
        raise ValueError('请先运行一键配置，补齐并校验 HuBERT 和示例音色。')
    report('加载 RVC v2 起始模型…')
    base=v.RVC(v.DEMO,report)
    gen=base.gen.requires_grad_(False)
    # These layers are not weight-normalized. Other tensors retain their original
    # checkpoint format, including weight_g/weight_v for the frozen convolutions.
    params={k:p.requires_grad_(True) for k,p in gen.named_parameters()
            if k.startswith(('emb_g.','dec.cond.','dec.conv_pre.','dec.conv_post.'))}
    optimizer=torch.optim.AdamW([dict(params=[p],lr=.002 if k=='emb_g.weight' else .00005)
                                for k,p in params.items()],weight_decay=0)
    dev=base.device
    bank=[]
    report('分段并提取音高和 HuBERT 特征…')
    with torch.no_grad():
        for x,x16,p,hz,voiced in samples(paths,stop,base.predictor):
            f=base.encoder(torch.from_numpy(x16).to(dev,base.dtype)[None]).last_hidden_state
            f=f.repeat_interleave(2,dim=1).float()
            f=torch.cat([f,f[:,-1:].expand(-1,len(p)-f.shape[1],-1)],1)
            lengths=torch.tensor([len(p)],device=dev)
            m,logs,mask=gen.enc_p(f,torch.from_numpy(p).to(dev)[None],lengths)
            bank.append((x,hz,voiced,m.cpu(),logs.cpu(),mask.cpu()))
            if len(bank)%10==0:
                report(f'已提取 {len(bank)} 个有声片段')
    if not bank:
        raise ValueError('未检测到有声片段。请使用清晰、无伴奏的单人录音。')
    del base.encoder
    windows=[torch.hann_window(n,device=dev) for n in (512,2048)]
    order=[]
    for i in range(steps):
        if stop.is_set():
            raise Cancelled
        if not order:
            order=list(range(len(bank)))
            random.shuffle(order)
        x,hz,voiced,m,logs,mask=bank[order.pop()]
        start=int(np.clip(random.choice(voiced)-24,0,len(hz)-48))
        end=start+48
        target=torch.from_numpy(x[start*480:end*480]).to(dev)[None]
        m,logs,mask=(a.to(dev) for a in (m,logs,mask))
        optimizer.zero_grad(set_to_none=True)
        g=gen.emb_g(base.sid).unsqueeze(-1)
        z=gen.flow((m+.25*logs.exp()*torch.randn_like(m))*mask,mask,g=g,reverse=True)
        pred=gen.dec(z[:,:,start:end],torch.from_numpy(hz[start:end]).to(dev)[None],g=g)[:,0]
        loss=0
        for win in windows:
            mag=torch.stft(torch.cat([target,pred]),len(win),len(win)//4,
                           window=win,return_complex=True).abs()
            a,b=mag.unbind()
            loss=loss+F.l1_loss((a+.01).log(),(b+.01).log())+(a-b).norm()/(a.norm()+.01)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        optimizer.step()
        if i%5==0 or i+1==steps:
            report(f'微调 {i+1} / {steps} 步 · 频谱损失 {loss.item():.3f}')
    if stop.is_set():
        raise Cancelled
    report('导出音色并验证推理…')
    ck=torch.load(v.DEMO,map_location='cpu',weights_only=True)
    for k,p in params.items():
        ck['weight'][k]=p.detach().cpu().to(ck['weight'][k].dtype)
    ck['info']=f'RVC v2 local adaptation, {steps} steps, {len(bank)} clips'
    output.mkdir(exist_ok=True,parents=True)
    safe=re.sub(r'[^\w-]','_',name.strip())[:32] or '我的音色'
    dest=output/(safe+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]+'.pth')
    tmp=dest.with_suffix('.part')
    try:
        torch.save(ck,tmp)
        test=v.RVC(tmp,lambda msg:None)
        y=test.convert(v.signal.resample_poly(bank[0][0],1,3)[:16000],0)
        if not np.isfinite(y).all() or np.max(np.abs(y))<1e-6:
            raise ValueError('模型自检失败，未发布该版本。')
        if stop.is_set():
            raise Cancelled
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest
