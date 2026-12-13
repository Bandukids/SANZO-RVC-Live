"""Install a pinned RVC archive as a pair of locally named inference files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile


class VoicePack:
    def __init__(self, library, name, meta):
        remote, self.size, self.sha = meta['archive']
        self.name = name
        self.archive = library.parent/'.downloads'/Path(remote).name
        self.folder = library/meta['category']/self.archive.name.split(' ')[0]
        self.model = self.folder/(name+'.pth')
        self.index = self.folder/(name+'.index')
        self.receipt = self.folder/'manifest.json'

    @property
    def files(self):
        return self.model, self.index

    def manifest(self):
        try:
            data = json.loads(self.receipt.read_text('utf8'))
            if (data['archive'] == self.sha and
                all(p.is_file() and p.stat().st_size == data[p.name]['size'] for p in self.files)):
                return data
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def verify(self, path):
        data = self.manifest()
        if data and path in self.files:
            with path.open('rb') as src:
                sha = hashlib.file_digest(src,'sha256').hexdigest()
            if sha == data[path.name].get('sha256'):
                return
        raise ValueError(f'{self.name} 文件不完整或已改变，请移出该角色文件夹后重新下载。')

    def install(self, fetch, report, stop):
        if self.manifest():
            for path in self.files:
                self.verify(path)
            return
        fetch(self.archive, report, stop)
        if stop.is_set():
            return
        report(f'正在校验并解压 {self.name}…')
        self.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=self.folder.parent) as tmp:
            stage = Path(tmp)/'voice'
            stage.mkdir()
            manifest = {'archive':self.sha}
            # Never extract to a path supplied by the archive. Verify the same
            # file handle used for decoding, even when reusing a cached ZIP.
            with self.archive.open('rb') as stream:
                if (self.archive.stat().st_size!=self.size or
                    hashlib.file_digest(stream,'sha256').hexdigest()!=self.sha):
                    raise ValueError('压缩包校验失败。')
                stream.seek(0)
                try:
                    with ZipFile(stream) as z:
                        members = [e for e in z.infolist() if not e.is_dir()
                                   and not e.filename.startswith('__MACOSX/')]
                        for path,limit in zip(self.files,(100_000_000,768_000_000)):
                            found = [e for e in members if e.filename.lower().endswith(path.suffix)]
                            if path==self.index and len(found)>1:
                                found = [e for e in found if Path(e.filename).name.startswith('added_')]
                            if len(found)!=1 or not 0<found[0].file_size<=limit:
                                raise ValueError(f'压缩包内的 {path.suffix} 文件缺失、重复或过大。')
                            entry = found[0]
                            sha = hashlib.sha256()
                            dst = stage/path.name
                            with z.open(entry) as src, dst.open('xb') as out:
                                while buf:=src.read(1024*1024):
                                    if stop.is_set():
                                        return
                                    if out.tell()+len(buf)>limit:
                                        raise ValueError('解压数据超过限制。')
                                    sha.update(buf)
                                    out.write(buf)
                            if dst.stat().st_size!=entry.file_size:
                                raise ValueError('解压文件不完整。')
                            if path==self.index:
                                with dst.open('rb') as idx:
                                    header = idx.read(16)
                                if (header[:4] not in (b'IwFl',b'IxF2') or
                                    int.from_bytes(header[4:8],'little')!=768 or
                                    not int.from_bytes(header[8:16],'little')):
                                    raise ValueError('音色包缺少有效的 768 维 RVC v2 索引。')
                            manifest[path.name] = {'sha256':sha.hexdigest(),'size':entry.file_size}
                except BadZipFile as exc:
                    raise ValueError('压缩包损坏，未安装音色。') from exc
            if stop.is_set():
                return
            (stage/self.receipt.name).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf8')
            if self.folder.exists():
                # Missing files can be restored, but never overwrite a user's edits.
                for p in self.files:
                    if p.exists():
                        with p.open('rb') as src:
                            if hashlib.file_digest(src,'sha256').hexdigest()!=manifest[p.name]['sha256']:
                                raise ValueError(f'{p.name} 与下载版本不同，请先移出原文件。')
                for p in self.files:
                    if not p.exists():
                        (stage/p.name).rename(p)
                (stage/self.receipt.name).replace(self.receipt)
            else:
                stage.rename(self.folder)
        # Only the app's verified download cache is disposable.
        try:
            self.archive.unlink()
        except OSError:
            pass
