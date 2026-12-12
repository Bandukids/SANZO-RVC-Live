"""Windows WebView2 host. One local pipe per session, no TCP dependency."""
from pathlib import Path
import json, subprocess, tempfile, threading, queue, time, os
from glass import Session, log, v

SDK = [
    v.HOME/"WebView2SDK",
    Path(r'C:\Program Files\Microsoft Office\root\Office16\ADDINS\Microsoft Power Query for Excel Integrated\bin'),
    Path(r'C:\Program Files\Logi\LogiPluginService')
]
CSC = Path(os.environ.get('WINDIR',r'C:\Windows'))/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'

def build(folder):
    exe = Path(folder)/'VoiceDesktop.exe'
    dlls = ('Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll')
    for sdk in SDK:
        if not all((sdk/f).is_file() for f in (*dlls,'WebView2Loader.dll')):
            continue
        result = subprocess.run([str(CSC),'/nologo','/platform:x64','/target:exe','/codepage:65001',
            '/out:'+str(exe),*['/reference:'+str(sdk/f) for f in dlls],str(v.HOME/'Desktop.cs')],
            capture_output=True,timeout=20)
        if result.returncode==0:
            return [str(exe),str(sdk),str(v.HOME/'studio.html'),str(v.HOME/'WebViewData')]
        log('编译失败 '+result.stdout.decode('gbk',errors='replace')[:500])
    raise RuntimeError('缺少可用的 WebView2 桌面组件')

def serve(proc,app):
    messages = queue.Queue()
    def reader():
        try:
            for line in proc.stdout:
                messages.put(line)
        finally:
            messages.put(None)
    threading.Thread(target=reader,daemon=True).start()
    ready = False
    while True:
        try:
            raw = messages.get(timeout=None if ready else 18)
        except queue.Empty:
            raise RuntimeError('内嵌窗口初始化超时')
        if raw is None:
            if ready and proc.wait(timeout=3)==0:
                return
            raise RuntimeError('内嵌窗口退出 '+str(proc.poll()))
        msg = json.loads(raw)
        try:
            data = app.command(msg)
        except Exception as exc:
            data = {'failure':str(exc)}
        if not ready:
            ready=True
            log('内嵌界面已连接')
        proc.stdin.write(json.dumps(dict(id=msg['id'],data=data))+'\n')
        proc.stdin.flush()

def main():
    app = Session()
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            args=build(tmp)
            with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  text=True,encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW) as proc:
                try:
                    serve(proc,app)
                finally:
                    app.stop.set()
                    if proc.poll() is None:
                        proc.terminate()
    except Exception as exc:
        log('内嵌窗口不可用 '+str(exc))
        if not app.mode:
            import glass
            glass.main()
    finally:
        app.stop.set()

if __name__=='__main__':
    main()
