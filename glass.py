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
        ins, outs = v.devices()
        self.choices = dict(mic={k:d for k,d in ins.items() if not v.is_wire(k) and
                            'cable output' not in k.lower() and 'voicemeeter' not in k.lower()},
                            speaker={k:d for k,d in outs.items() if not v.is_wire(k)},
                            wire={k:d for k,d in outs.items() if v.is_wire(k) and '16ch' not in k.lower()},
                            speed=v.SPEED)
        try:
            cfg = json.loads(v.PREF.read_text('utf8'))
        except (OSError,ValueError):
            cfg = {}
        self.path = Path(cfg.get('path',''))
        if not self.path.is_file():
            self.path = v.DEMO
        self.cfg = {}
        for k,opts in self.choices.items():
            pref = dict(mic='UGREEN',speaker='High Definition Audio Device',wire='CABLE Input',speed='均衡')[k]
            self.cfg[k] = cfg.get(k) if cfg.get(k) in opts else next((n for n in opts if pref in n),next(iter(opts),''))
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
        self.result = ''

    def report(self,msg):
        self.status = msg

    def state(self):
        return dict(mode=self.mode,muted=self.muted,status=self.status,error=self.error,result=self.result,
                    levels=list(map(float,self.levels)),clip=self.clip is not None,
                    model=self.path.name if self.path.is_file() else '',hub=v.HUB.is_file())

    def training(self,d):
        import training as tr
        cmd=d['cmd']
        if self.mode and cmd!='dataset':
            raise ValueError('请先停止当前操作。')
        data=tr.Recordings()
        note=''
        versions={p.name:p for p in tr.OUTPUT.glob('*.pth') if p.is_file()}
        if v.DEMO.is_file():
            versions[v.DEMO.name]=v.DEMO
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
            self.path=versions[d['version']]
            self.error=''
            self.report('已选择音色，请戴耳机试听。')
        elif cmd=='train':
            rows=data.public()
            duration=sum(r['seconds'] for r in rows)
            if not all(r['ok'] for r in rows):
                raise ValueError('录音已移动或变更，请移除异常项后重新添加。')
            if not 10<=duration<=1800:
                raise ValueError('简易版支持 10 秒至 30 分钟录音。')
            steps=int(d['steps'])
            if steps not in (100,500,1500):
                raise ValueError('请选择有效的训练档位。')
            paths=[r['path'] for r in data.items]
            self.cache=(None,None)
            self.warmed=None
            self.mode,self.error,self.result='train','',''
            self.stop.clear()
            self.report('正在准备训练…')
            def worker():
                try:
                    dst=tr.train(paths,d.get('name',''),steps,self.report,self.stop)
                    self.result=dst.name
                    self.report('训练完成，在「训练」中选用新音色后即可试听。')
                except tr.Cancelled:
                    self.report('已取消训练，既有音色未改变。')
                except Exception as exc:
                    self.error=str(exc)[:260]
                    (v.HOME/'voice-error.log').write_text(traceback.format_exc(),'utf8')
                finally:
                    self.mode=''
            threading.Thread(target=worker,daemon=True).start()
        return dict(rows=data.public(),versions=sorted(versions,key=lambda n:versions[n].stat().st_mtime,reverse=True),
                    note=note,**self.state())

    def command(self,d):
        cmd = d['cmd']
        if cmd in ('dataset','add_audio','remove_audio','train','use_voice'):
            return self.training(d)
        if cmd=='init':
            return dict(options={k:list(o) for k,o in self.choices.items()},cfg=self.cfg,
                        params=self.params,presets=v.PRESETS,**self.state())
        if cmd=='stop':
            self.stop.set()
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
                    self.error = ''
                    self.report('音色已导入，请先试听。')
            finally:
                root.destroy()
            return dict(picked=bool(p),**self.state())
        elif cmd in ('save','monitor','live','preview','replay'):
            params = tuple(int(x) for x in d['params'])
            if len(params)!=3 or not all(a<=x<=b for x,(a,b) in zip(params,[(-12,12),(0,180),(-75,-20)])):
                raise ValueError('参数超出范围')
            cfg = d['cfg']
            if cfg['effect'] not in v.PRESETS or any(cfg[k] not in opts and (opts or cfg[k]) for k,opts in self.choices.items()):
                raise ValueError('请重新选择设备')
            if self.mode and (cmd!='save' or cfg!=self.cfg):
                raise ValueError('请先停止当前操作')
            self.params,self.cfg = params,cfg
            settings = dict(cfg,path=str(self.path),pitch=params[0],gain=params[1],gate=params[2])
            v.PREF.write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
            if cmd!='save':
                mic = self.choices['mic'][cfg['mic']]
                k = 'wire' if cmd=='live' else 'speaker'
                dest = self.choices[k][cfg[k]]
                self.mode,self.error,self.muted = cmd,'',False
                self.stop.clear()
                self.report('正在准备音频设备…')
                def work():
                    try:
                        v.run_audio(self,mic,dest,cfg['effect'],self.path,v.SPEED[cfg['speed']],
                                    cmd in ('preview','replay'),replay=cmd=='replay',monitor=cmd=='monitor')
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
