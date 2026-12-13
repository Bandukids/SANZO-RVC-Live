"""Fetch the signed Android release without a GitHub account or CLI."""
import hashlib
import os
import sys
import tempfile
import webbrowser
from pathlib import Path
from urllib.request import urlopen

FOLDER = Path(__file__).resolve().parent / "models" / "mobile"
NAME = "SANZO-RVC-Live-Android.apk"
TAG = "v0.2.0"
URL = f"https://github.com/Bandukids/SANZO-RVC-Live/releases/download/{TAG}/{NAME}"
SHA256 = "1703122cb4ffc275e1a6a81d668bcd5083d7805ad24de65da7921d760c15a8d4"
SIZE = 42836993


def verified(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()==SHA256


def fetch():
    FOLDER.mkdir(parents=True,exist_ok=True)
    dest=FOLDER/NAME
    if dest.exists() and not verified(dest):
        dest=dest.with_name(f"{dest.stem}-{TAG}.apk")
    if dest.exists():
        if verified(dest):
            return dest
        raise ValueError("同名文件已存在且校验不符，请先移走该文件。")
    local=Path.home()/'Downloads'/NAME
    with tempfile.TemporaryDirectory(dir=FOLDER) as tmp:
        part=Path(tmp)/NAME
        with (local.open('rb') if verified(local) else urlopen(URL,timeout=60)) as src, part.open('xb') as f:
            while block:=src.read(256*1024):
                if f.tell()+len(block)>SIZE:
                    raise ValueError("安装包大小超出预期。")
                f.write(block)
                print(f"\r正在获取安卓安装包  {100*f.tell()/SIZE:.0f}%",end='',flush=True)
        if not verified(part):
            raise ValueError("安装包校验失败，未保存。")
        part.rename(dest)
    return dest


if __name__=='__main__':
    try:
        output=fetch()
        print("\nAPK 校验通过",output)
        if '--check' not in sys.argv and os.name=='nt':
            os.startfile(str(FOLDER))
    except (OSError,ValueError) as exc:
        print("\n",exc,"\n也可用浏览器下载到系统下载目录，再重新运行本程序校验。\n",URL)
        if '--check' not in sys.argv:
            webbrowser.open(URL)
        sys.exit(1)
