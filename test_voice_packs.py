"""Verify catalog, archive handling and selection without using the network."""
import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import glass
import voice_studio as v
from voice_packs import VoicePack


class VoicePackTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.stop=threading.Event()
        self.fetch=lambda *args:None
        self.report=lambda msg:None

    def fixture(self, extra=None, dim=768):
        cache=self.root/'.downloads'
        cache.mkdir(exist_ok=True)
        path=cache/'test-jp 100 epochs 48k v2.zip'
        with ZipFile(path,'w') as z:
            z.writestr('nested/voice.pth', b'fixture')
            z.writestr('nested/added_model.index', b'IwFl'+dim.to_bytes(4,'little')+(4).to_bytes(8,'little'))
            z.writestr('../outside.txt', b'ignore')
            if extra:
                z.writestr(extra,b'extra')
        meta={'category':'原神','archive':[path.name,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest()]}
        return VoicePack(self.root/'library','原神-测试',meta)

    def test_roles(self):
        self.assertEqual(len(v.PACKS),47)
        with patch.object(v,'devices',return_value=({},{})):
            session=glass.Session()
        rows={r['name']:r for r in session.command({'cmd':'catalog'})['catalog']}
        for name in ('芙宁娜','雷电将军','纳西妲','神里绫华','钟离','温迪','那维莱特','达达利亚'):
            row=rows['原神-'+name]
            self.assertEqual((row['category'],row['rate'],row['paired']),('原神','48k',True))
        self.assertEqual(rows['原神-那维莱特']['slug'],'neuvillette-jp')
        self.assertEqual(rows['原神-荒泷一斗']['rate'],'40k')

    def test_safe_install_and_reuse(self):
        pack=self.fixture()
        pack.install(self.fetch,self.report,self.stop)
        self.assertTrue(pack.manifest())
        self.assertEqual(pack.model.read_bytes(),b'fixture')
        self.assertFalse(pack.archive.exists())
        self.assertFalse(list(self.root.rglob('outside.txt')))
        with patch.dict(v.PACK_FILES,{p:pack for p in pack.files}):
            self.assertEqual(v.paired_index(pack.model,{}),pack.index)
        pack.install(lambda *a:self.fail('unneeded download'),self.report,self.stop)
        pack.model.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            pack.verify(pack.model)

    def test_bad_checksum(self):
        pack=self.fixture()
        pack.sha='0'*64
        with self.assertRaisesRegex(ValueError,'校验'):
            pack.install(self.fetch,self.report,self.stop)
        self.assertFalse(pack.folder.exists())

    def test_bad_index_or_duplicate_voice(self):
        for extra,dim in [(None,256),('second.pth',768)]:
            pack=self.fixture(extra,dim)
            with self.assertRaises(ValueError):
                pack.install(self.fetch,self.report,self.stop)
            self.assertFalse(pack.folder.exists())

    def test_cancel_keeps_cache(self):
        pack=self.fixture()
        pack.install(self.fetch,lambda msg:self.stop.set(),self.stop)
        self.assertFalse(pack.folder.exists())
        self.assertTrue(pack.archive.is_file())
        self.stop.clear()
        pack.install(self.fetch,self.report,self.stop)
        self.assertTrue(pack.manifest())

    def test_repair_keeps_existing_files(self):
        pack=self.fixture()
        content=pack.archive.read_bytes()
        pack.install(self.fetch,self.report,self.stop)
        pack.index.unlink()
        pack.archive.write_bytes(content)
        pack.model.write_bytes(b'private')
        with self.assertRaisesRegex(ValueError,'不同'):
            pack.install(self.fetch,self.report,self.stop)
        self.assertEqual(pack.model.read_bytes(),b'private')
        pack.model.write_bytes(b'fixture')
        pack.install(self.fetch,self.report,self.stop)
        self.assertTrue(pack.manifest())
