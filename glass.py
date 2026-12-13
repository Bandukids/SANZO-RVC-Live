"""Local-only UI bridge. Audio stays on the Windows host."""
import json, secrets, subprocess, threading, time, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import voice_studio as v

def log(msg):
    print(msg,flush=True)
    try:
        with (v.HOME/'startup.log').open('a',encoding='utf8') as f:
            print(time.strftime('%Y-%m-%d %H:%M:%S'), msg,file=f)
    except OSError:
        pass

class Session:
    def __init__(self):
        self.choices = dict(v.device_choices(),speed=v.SPEED)
        try:
            cfg = json.loads(v.PREF.read_text('utf8'))
        except (OSError,ValueError):
            cfg = {}
        self.path = Path(cfg.get('path') or v.DEMO)
        self.method = cfg.get('method','自动')
        self.strength = cfg.get('strength',40)
        self.bindings = cfg.get('bindings',{})
        self.cfg = {k:v.initial_choice(cfg,k,opts) for k,opts in self.choices.items()}
        self.cfg['effect'] = cfg.get('effect','RVC' if self.path.is_file() else '明亮')
        self.stop = threading.Event()
        self.cache = (None,None)
        self.clip = None
        self.levels = (0,0,0)
        self.muted = False
        self.mute_epoch = 0
        self.mode = ''
        self.params = (cfg.get('pitch',0),cfg.get('gain',90),cfg.get('gate',-56))
        self.status = '戴好耳机，录 4 秒试听。'
        self.error = ''
        self.gate_hint = None
        self.result = ''

    def report(self,msg):
        self.status = msg

    def state(self):
        index = v.paired_index(self.path,self.bindings)
        key,model = self.cache
        available = self.path.is_file()
        loaded = (available and model and key.path==self.path and key.method==self.method
                  and key.strength==self.strength and key.index==(index if self.strength else None))
        return dict(mode=self.mode,muted=self.muted,status=self.status,error=self.error,result=self.result,
                    levels=list(map(float,self.levels)),clip=self.clip is not None,
                    gate_hint=self.gate_hint if self.error else None,
                    method=self.method,strength=self.strength,index=index.name if index else '',
                    manual=str(self.path) in self.bindings,rmvpe=v.PITCH_NET.is_file(),
                    engine=model.label if loaded else '',
                    model=self.path.name if available else '',
                    missing_voice=self.path.name if self.path!=v.DEMO and not available else '',
                    hub=v.HUB.is_file())

    def save(self):
        pitch,gain,gate = self.params
        settings = dict(self.cfg,path=str(self.path),pitch=pitch,gain=gain,gate=gate,
                        method=self.method,strength=self.strength,bindings=self.bindings)
        tmp = v.PREF.with_suffix('.tmp')
        tmp.write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
        tmp.replace(v.PREF)

    def engine_options(self,d):
        if self.mode:
            raise ValueError('请先停止当前操作。')
        if d['cmd']=='engine':
            method,strength=d['method'],int(d['strength'])
            if method not in ('自动','RMVPE','自相关') or not 0<=strength<=100:
                raise ValueError('无效的音高或索引设置。')
            if method=='RMVPE' and not v.PITCH_NET.is_file():
                raise ValueError('请先下载 RMVPE。')
            self.method,self.strength=method,strength
        elif d['cmd']=='clear_index':
            self.bindings.pop(str(self.path),None)
        else:
            if not self.path.is_file():
                raise ValueError('请先选用音色。')
            root=v.tk.Tk()
            root.withdraw()
            root.attributes('-topmost',True)
            try:
                p=v.filedialog.askopenfilename(parent=root,title='选择与当前音色配套的可信 FAISS 索引',
                                               filetypes=[('FAISS','*.index')])
                if not p:
                    return self.state()
                self.bindings[str(self.path)]=p
            finally:
                root.destroy()
        self.error=''
        self.gate_hint=None
        self.save()
        self.report('声音设置已保存。')
        return self.state()

    def catalog(self):
        rows=[]
        hub=v.HUB.is_file()
        for name,row in v.CATALOG.items():
            if name in v.PACKS:
                pack=v.PACKS[name]
                ready=bool(pack.manifest())
                slug,epochs,_,rate,_=pack.archive.name.split()
                rows.append(dict(name=name,source='ArkanDash',category=row['category'],
                                 slug=slug,epochs=epochs.replace('1k','1000'),rate=rate,
                                 size=(0 if ready else pack.size)+(0 if hub else 189206711),
                                 voice=ready,paired=True,ready=ready and hub))
                continue
            paths=v.online_files(name)
            missing=[p for p in paths if not p.is_file()]
            size=sum(v.REMOTE[p][1] for p in missing)
            if not hub:
                missing.append(v.HUB)
                size+=189206711
            rows.append(dict(name=name,source=row['repo'].split('/')[0],
                             category=row.get('category',''),slug=row.get('slug',''),
                             size=size,
                             voice=paths[0] not in missing,paired=len(paths)>1,ready=not missing))
        local=[]
        for version,path in v.local_voices(self.path,v.ASSETS/'trained').items():
            index=v.paired_index(path,self.bindings)
            folder=path.parent.relative_to(v.LIBRARY).as_posix() if path.is_relative_to(v.LIBRARY) else ''
            local.append(dict(version=version,name=path.name,custom=v.custom_voice(path),
                              folder=folder if folder!='.' else '',selected=path==self.path,
                              index=index.name if index and index.is_file() else ''))
        return dict(catalog=rows,local=local,**self.state())

    def download(self,d):
        if self.mode:
            raise ValueError('请先停止当前操作。')
        name=d['name']
        if name=='RMVPE':
            paths=[v.PITCH_NET]
        elif name=='demo':
            paths=[v.HUB,v.DEMO]
        elif name in v.PACKS:
            paths=[v.HUB]
        elif name in v.CATALOG:
            paths=[v.HUB,*v.online_files(name)]
        else:
            raise ValueError('音色不在内置目录中。')
        self.stop.clear()
        self.mode,self.error='download',''
        self.gate_hint=None
        self.report('连接模型仓库…')
        def worker():
            try:
                for path in paths:
                    if self.stop.is_set():
                        break
                    v.fetch(path,self.report,self.stop)
                if name in v.PACKS and not self.stop.is_set():
                    v.PACKS[name].install(v.fetch,self.report,self.stop)
                if self.stop.is_set():
                    self.report('下载已停止，已有文件和下载进度已保留。')
                else:
                    self.report(name+' 下载并校验完成。')
            except Exception as exc:
                self.error=str(exc)[:260]
            finally:
                self.mode=''
        threading.Thread(target=worker,daemon=True).start()
        return self.state()

    def training(self,d):
        import training as tr
        cmd=d['cmd']
        if self.mode and cmd!='dataset':
            raise ValueError('请先停止当前操作。')
        data=tr.Recordings()
        note=''
        versions=v.local_voices(self.path,tr.OUTPUT)
        if cmd=='add_audio':
            root=v.tk.Tk()
            root.withdraw()
            root.attributes('-topmost',True)
            try:
                paths=v.filedialog.askopenfilenames(parent=root,title='选择同一个人的清晰干声',
                    filetypes=[('音频','*.wav *.flac *.mp3 *.ogg')])
            finally:
                root.destroy()
            if paths:
                skipped=data.add(paths)
                note=f'新增 {len(paths)-len(skipped)} 条。跳过重复、过短或无法读取的文件 {len(skipped)} 条。'
        elif cmd=='remove_audio':
            data.remove(d['uid'])
        elif cmd=='use_voice':
            if d['version'] not in versions:
                raise ValueError('音色已移动或删除，请点击「刷新音色」后重新选择。')
            self.path=versions[d['version']]
            self.cfg['effect']='RVC'
            self.error=''
            self.gate_hint=None
            self.report('已选择「'+self.path.stem+'」，请戴耳机试听。')
        elif cmd=='train':
            rows=data.public()
            duration=sum(r['seconds'] for r in rows)
            if not all(r['ok'] for r in rows):
                raise ValueError('录音已移动或变更，请移除异常项后重新添加。')
            if not 10<=duration<=1800:
                raise ValueError('支持 10 秒至 30 分钟录音。')
            mode=d.get('method','quick')
            steps=int(d['steps'])
            if steps not in {'quick':(100,500,1500),'full':(1,5,20,50,100,200)}.get(mode,()):
                raise ValueError('请选择有效的训练档位。')
            paths=[r['path'] for r in data.items]
            self.cache=(None,None)
            self.warmed=None
            self.mode,self.error,self.result='train','',''
            self.gate_hint=None
            self.stop.clear()
            self.report('正在准备训练…')
            def worker():
                try:
                    if mode=='full':
                        import full_training
                        dst=full_training.train(paths,d.get('name',''),steps,self.report,self.stop,
                                                resume=bool(d.get('resume')))
                    else:
                        dst=tr.train(paths,d.get('name',''),steps,self.report,self.stop)
                    self.result=dst.name
                    self.report('训练完成，在「训练」中选用新音色后即可试听。')
                except tr.Cancelled:
                    self.report('训练已停止，既有音色未改变。')
                except Exception as exc:
                    self.error=str(exc)[:260]
                    (v.HOME/'voice-error.log').write_text(traceback.format_exc(),'utf8')
                finally:
                    self.mode=''
            threading.Thread(target=worker,daemon=True).start()
        return dict(rows=data.public(),versions=list(versions),
                    note=note,**self.state())

    def command(self,d):
        cmd = d['cmd']
        if cmd=='catalog':
            return self.catalog()
        if cmd=='download':
            return self.download(d)
        if cmd in ('engine','pick_index','clear_index'):
            return self.engine_options(d)
        if cmd in ('dataset','add_audio','remove_audio','train','use_voice'):
            return self.training(d)
        if cmd=='refresh':
            if self.mode:
                raise ValueError('请先停止当前操作，再刷新设备。')
            choices,selected,self.error = v.refresh_devices(self.cfg)
            self.gate_hint = None
            self.choices.update(choices)
            self.cfg.update(selected)
            self.report('设备已刷新，请确认麦克风和试听耳机。')
        if cmd in ('init','refresh'):
            return dict(options={k:list(o) for k,o in self.choices.items()},cfg=self.cfg,
                        params=self.params,presets=v.PRESETS,block_ms=v.SPEED,**self.state())
        if cmd=='stop':
            self.stop.set()
            if self.mode=='download':
                self.report('正在停止下载，等待当前网络读取结束…')
            elif self.mode=='train':
                self.report('正在停止训练，请保持窗口开启…')
        elif cmd=='mute' and self.mode in ('live','monitor'):
            self.mute_epoch += 1
            self.muted = not self.muted
        elif cmd=='sound_settings':
            v.os.startfile('ms-settings:sound')
        elif cmd=='yy':
            v.Studio.open_yy(self)
        elif cmd=='driver' and not self.mode:
            v.Studio.install_driver(self)
        elif cmd=='pick' and not self.mode:
            root = v.tk.Tk()
            root.withdraw()
            root.attributes('-topmost',True)
            try:
                p = v.filedialog.askopenfilename(parent=root,title='导入可信 RVC 音色',filetypes=[('RVC','*.pth *.pt')])
                if p:
                    self.path = Path(p)
                    self.cfg['effect']='RVC'
                    self.error = ''
                    self.gate_hint = None
                    self.report('音色已导入，请先试听。')
            finally:
                root.destroy()
            return dict(picked=bool(p),**self.state())
        elif cmd in ('save','monitor','live','preview','replay'):
            params = tuple(int(x) for x in d['params'])
            if len(params)!=3 or not all(a<=x<=b for x,(a,b) in zip(params,[(-12,12),(0,180),(-75,-20)])):
                raise ValueError('参数超出范围')
            cfg = d['cfg']
            if cfg['effect'] not in v.PRESETS or any(cfg[k] not in opts and (k=='speed' or cfg[k]) for k,opts in self.choices.items()):
                raise ValueError('请点击「刷新设备」并重新选择。')
            if self.mode and (cmd!='save' or cfg!=self.cfg):
                raise ValueError('请先停止当前操作')
            if self.gate_hint is not None and (params[2]!=self.params[2] or cfg['effect']!='RVC'):
                self.error,self.gate_hint = '',None
                self.report('已保留录音，可用当前设置重听。')
            self.params,self.cfg = params,cfg
            self.save()
            if cmd!='save':
                mic = self.choices['mic'].get(cfg['mic'])
                k = 'wire' if cmd=='live' else 'speaker'
                dest = self.choices[k].get(cfg[k])
                if dest is None or (mic is None and cmd!='replay'):
                    raise ValueError('请点击「刷新设备」并确认输入和输出设备。')
                self.mode,self.error,self.muted = cmd,'',False
                self.gate_hint = None
                self.stop.clear()
                self.report('正在准备音频设备…')
                def work():
                    try:
                        v.run_audio(self,mic,dest,cfg['effect'],self.path,v.SPEED[cfg['speed']],
                                    cmd in ('preview','replay'),replay=cmd=='replay',monitor=cmd=='monitor')
                    except v.GateTooHigh as e:
                        if not self.stop.is_set():
                            self.error,self.gate_hint = str(e),e.suggested
                    except Exception as e:
                        if not self.stop.is_set():
                            self.error = str(e)[:300]
                            (v.HOME/'voice-error.log').write_text(traceback.format_exc(),'utf8')
                    finally:
                        if self.stop.is_set():
                            self.report('已停止，麦克风已释放。')
                        self.levels = (0,0,0)
                        self.muted = False
                        self.mode = ''
                threading.Thread(target=work,daemon=True).start()
        return self.state()

class Bridge(BaseHTTPRequestHandler):
    timeout = 1
    def log_message(self,*args):
        pass
    def reply(self,data,kind='application/json'):
        body = (data if isinstance(data,str) else json.dumps(data)).encode()
        self.send_response(200)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:")
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path!='/':
            return self.send_error(404)
        log('浏览器已请求界面')
        self.reply((v.HOME/'studio.html').read_text('utf8'),'text/html')
    def do_POST(self):
        server = self.server
        if (self.path!='/api' or self.headers.get('Origin')!=server.origin or
                not secrets.compare_digest(self.headers.get('X-Key',''),server.key)):
            return self.send_error(403)
        try:
            n = int(self.headers.get('Content-Length',0))
            if not 0<n<=8192:
                return self.send_error(400)
            d = json.loads(self.rfile.read(n))
            if d.get('cmd')=='init':
                log('浏览器已连接')
            if d.get('cmd')=='close':
                server.session.stop.set()
                server.closing = time.monotonic()
            else:
                server.closing = None
            server.seen = time.monotonic()
            result = server.session.command(d)
            server.seen = time.monotonic()
            self.reply(result)
        except Exception as e:
            self.reply({'failure':str(e)})

def browser():
    with HTTPServer(('127.0.0.1',0),Bridge) as server:
        server.session = Session()
        server.key = secrets.token_urlsafe(32)
        server.origin = 'http://127.0.0.1:'+str(server.server_port)
        url = server.origin+'/#'+server.key
        log('等待浏览器连接 '+server.origin)
        print('若窗口未打开，可将下方完整地址复制到本机浏览器。请勿分享此地址。\n'+url,flush=True)
        edge = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        try:
            subprocess.Popen([str(edge),'--app='+url,'--window-size=1080,820'])
        except OSError:
            webbrowser.open(url)
        server.timeout = .3
        initial = time.monotonic()
        server.seen = None
        server.closing = None
        try:
            while True:
                server.handle_request()
                now = time.monotonic()
                if server.seen is None:
                    if now-initial>25:
                        log('25 秒内未收到界面初始化请求，切换经典版')
                        break
                    continue
                if server.closing and now-server.closing>3:
                    break
                elapsed = now-server.seen
                if elapsed>10 and server.session.mode and not server.session.stop.is_set():
                    log('界面失联，停止音频并等待重连')
                    server.session.stop.set()
                if elapsed>180:
                    log('界面离线超过 3 分钟，结束服务')
                    break
        finally:
            server.session.stop.set()
    return server.seen is not None

def main():
    try:
        if browser():
            return
    except OSError as e:
        log('浏览器服务启动失败 '+str(e))
    root = v.tk.Tk()
    v.Studio(root)
    root.mainloop()

if __name__=='__main__':
    main()
