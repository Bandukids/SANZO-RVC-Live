"""Single-speaker RVC v2, 48 kHz. Uses the 2.2.231006 model and losses (infer/LICENSE)."""
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

import training as tr
import voice_studio as v
from pitch_model import mel_bank
import retrieval

# Frame rate 100 Hz, decoder training window 360 ms.
CONFIG = [1025,36,192,192,768,2,6,3,0,'1',[3,7,11],[[1,3,5]]*3,
          [12,10,2,2],512,[24,20,4,4],109,256,48000]
HOP = 480
BATCH = 2


def check(stop):
    if stop.is_set():
        raise tr.Cancelled


def extract(paths, report, stop):
    report('提取 HuBERT 特征与 RMVPE 音高…')
    encoder = v.load_encoder('cuda', torch.float16)
    predictor = v.pitch_predictor('cuda', 'RMVPE', report)
    bank = []
    with torch.no_grad():
        for x, x16, pitch, hz, _ in tr.samples(paths, stop, predictor):
            feat = encoder(torch.from_numpy(x16)[None].to('cuda',torch.float16)).last_hidden_state
            bank.append((x, feat[0].float().cpu().numpy(), pitch, hz))
            if len(bank) % 5 == 0:
                report(f'特征提取 · {len(bank)} 个有声片段')
    if not bank:
        raise ValueError('未找到有声片段。请添加清晰的单人干声。')
    return bank


def batch(clips):
    # Pad only after duplicating each clip's last available HuBERT frame.
    lengths = [len(c[2]) for c in clips]
    size = max(lengths)
    wave, feats, pitch, f0 = [], [], [], []
    for (x, f, p, hz), n in zip(clips, lengths):
        frames = np.repeat(f, 2, axis=0)[:n]
        frames = np.pad(frames, ((0,n-len(frames)), (0,0)), mode='edge')
        feats.append(np.pad(frames, ((0,size-n),(0,0))))
        wave.append(np.pad(x, (0,(size-n)*HOP)))
        pitch.append(np.pad(p, (0,size-n)))
        f0.append(np.pad(hz, (0,size-n)))
    return [torch.as_tensor(np.asarray(a), device='cuda') for a in
            (wave, feats, pitch, f0, np.asarray(lengths,dtype='int64'))]


def optimize(loss, network, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 100., error_if_nonfinite=True)
    optimizer.step()


def step(clips, gen, disc, opt_g, opt_d, window, basis):
    from infer.lib.infer_pack.commons import slice_segments
    wav, phone, pitch, hz, lengths = batch(clips)
    speakers = torch.zeros_like(lengths)

    def spectrum(x):
        padded = F.pad(x, (784,784), mode='reflect')
        z = torch.stft(padded,2048,HOP,window=window,center=False,return_complex=True)
        return (z.abs().square()+1e-6).sqrt()

    def mel(mag):
        return (basis @ mag).clamp_min(1e-5).log()

    spec = spectrum(wav)
    fake, starts, _, mask, latent = gen(phone,lengths,pitch,hz,spec,lengths,speakers)
    real = slice_segments(wav[:,None], starts*HOP, CONFIG[1]*HOP)
    real_scores, fake_scores, _, _ = disc(real, fake.detach())
    d_loss = sum((1-r).square().mean()+f.square().mean()
                 for r,f in zip(real_scores, fake_scores))
    optimize(d_loss, disc, opt_d)
    opt_d.zero_grad(set_to_none=True)
    disc.requires_grad_(False)
    try:
        _, scores, rmap, fmap = disc(real, fake)
        adversarial = sum((1-s).square().mean() for s in scores)
        matching = sum(F.l1_loss(a,b) for r,f in zip(rmap,fmap) for a,b in zip(r,f))
        reference = slice_segments(mel(spec), starts, CONFIG[1])
        reconstruction = F.l1_loss(mel(spectrum(fake[:,0])), reference)
        _, zp, mean, log_p, _, log_q = latent
        kl = log_p-log_q-.5 + .5*(zp-mean).square()*torch.exp(-2*log_p)
        g_loss = adversarial + 2*matching + 45*reconstruction + (kl*mask).sum()/mask.sum()
        optimize(g_loss, gen, opt_g)
    finally:
        disc.requires_grad_(True)
    return g_loss.item(), d_loss.item()


def save_state(path, networks, optimizers, done, fingerprint):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    try:
        torch.save(dict(nets=[m.state_dict() for m in networks],
                        opts=[o.state_dict() for o in optimizers],
                        done=done, fingerprint=fingerprint),tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def fit(bank, epochs, report, stop, checkpoint, fingerprint, resume):
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid, MultiPeriodDiscriminatorV2
    report('准备 v2 生成器和多周期判别器…')
    gen = SynthesizerTrnMs768NSFsid(*CONFIG,is_half=False)
    disc = MultiPeriodDiscriminatorV2()
    nets = gen,disc
    state = None
    if resume:
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['fingerprint'] != fingerprint:
            raise ValueError('录音清单或文件有变动。请恢复原清单或选择新训练。')
    done = state['done'] if state else 0
    rounds = math.ceil(len(bank)/BATCH)
    total = epochs*rounds
    if done > total:
        raise ValueError('已训练的步数超过目标，请调高目标轮数。')
    for i,(net,path) in enumerate(zip(nets,(v.GENERATOR,v.DISCRIMINATOR))):
        weights = state['nets'][i] if state else torch.load(path,map_location='cpu',weights_only=True)['model']
        net.load_state_dict(weights,strict=True)
        net.cuda().train()
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(.8,.99), eps=1e-9) for m in nets]
    if state:
        for opt, saved in zip(optimizers,state['opts']):
            opt.load_state_dict(saved)
    del state,weights
    window = torch.hann_window(2048,device='cuda')
    basis = mel_bank(48000,2048).cuda()
    while done < total:
        epoch = done//rounds
        order = list(range(len(bank)))
        random.Random(1234+epoch).shuffle(order)
        for opt in optimizers:
            opt.param_groups[0]['lr'] = 1e-4*(.999875**epoch)
        for b in range(done % rounds, rounds):
            if stop.is_set():
                if done:
                    report('正在保存训练断点，请保持窗口开启…')
                    save_state(checkpoint,nets,optimizers,done,fingerprint)
                raise tr.Cancelled
            rows = [bank[i] for i in order[b*BATCH:(b+1)*BATCH]]
            gl, dl = step(rows,gen,disc,*optimizers,window,basis)
            done += 1
            if done % 5 == 0 or done == 1 or done % rounds == 0:
                report(f'第 {epoch+1}/{epochs} 轮 · {done} / {total} 步 · G {gl:.2f} · D {dl:.2f}')
            if done % 500 == 0 and done < total:
                save_state(checkpoint,nets,optimizers,done,fingerprint)
    # A final checkpoint allows re-export after interruption or a longer run.
    save_state(checkpoint,nets,optimizers,done,fingerprint)
    return dict(weight={k:t.detach().cpu().half() for k,t in gen.state_dict().items()
                        if not k.startswith('enc_q.')},
                config=CONFIG, info=f'{epochs}epoch, {done} steps', sr='48k',f0=1,version='v2')


def train(paths, name, epochs, report, stop, output=tr.OUTPUT, resume=False):
    if not torch.cuda.is_available():
        raise ValueError('完整训练需要 NVIDIA CUDA。')
    safe = re.sub(r'[^\w-]','_',name.strip())[:32] or '我的音色'
    fingerprint = hashlib.sha256(json.dumps([(str(p),Path(p).stat().st_mtime_ns,
                                     Path(p).stat().st_size) for p in paths]).encode()).hexdigest()
    checkpoint = output/'checkpoints'/(safe+'.ckpt')
    if resume and not checkpoint.is_file():
        raise ValueError('未找到同名断点，请确认名称或选择新训练。')
    if not resume and checkpoint.exists():
        raise ValueError('已有同名断点。请选择续训或为新音色换个名称。')
    v.ensure_engine(report)
    retrieval.backend()
    for p in (v.HUB,v.PITCH_NET,v.GENERATOR,v.DISCRIMINATOR):
        check(stop)
        v.fetch(p,report,stop)
    check(stop)
    bank = extract(paths,report,stop)
    check(stop)
    weights = fit(bank,epochs,report,stop,checkpoint,fingerprint,resume)
    check(stop)
    report('正在创建 768 维检索索引…')
    dest = output/(safe+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]+'.pth')
    tmp, idx = dest.with_suffix('.pth.part'),dest.with_suffix('.index.part')
    try:
        retrieval.build(idx,[row[1] for row in bank])
        check(stop)
        torch.save(weights,tmp)
        report('正在验证新音色和索引…')
        test = v.RVC(tmp,report,'RMVPE',idx,40)
        y = test.convert(v.signal.resample_poly(bank[0][0],1,3)[:16000],0)
        if not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-6:
            raise ValueError('新音色自检失败，已保留断点。')
        check(stop)
        idx.rename(dest.with_suffix('.index'))
        tmp.rename(dest)
        return dest
    finally:
        tmp.unlink(missing_ok=True)
        idx.unlink(missing_ok=True)
