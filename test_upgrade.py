"""Offline tests for downloads, voice settings, retrieval, and local training."""
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import glass
import retrieval
import training
import voice_studio as v


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(v, 'PREF', self.folder/'settings.json'))
        self.enterContext(patch.object(v, 'devices', return_value=({},{})))
        self.app = glass.Session()

    def test_catalog(self):
        options = self.app.command({'cmd':'catalog'})['catalog']
        self.assertEqual(len(options), len(v.CATALOG))
        self.assertTrue({'男声-青年','女声-雅琳御姐','maobailing_rvc'} <= {o['name'] for o in options})
        hashes = set()
        for row in options:
            if row['name'] in v.PACKS:
                pack = v.PACKS[row['name']]
                self.assertEqual(row['category'],'原神')
                self.assertEqual(pack.archive.name,Path(v.FILES[pack.archive][0]).name)
                self.assertEqual(pack.model.stem,row['name'])
                self.assertEqual(pack.index,pack.model.with_suffix('.index'))
                self.assertRegex(pack.sha,r'^[0-9a-f]{64}$')
                self.assertNotIn(pack.sha,hashes)
                hashes.add(pack.sha)
                continue
            for p in v.online_files(row['name']):
                remote, sha = v.FILES[p]
                if row['category']=='MyGO':
                    self.assertEqual(p.parent, v.LIBRARY/'MyGO')
                    self.assertEqual(p.stem,row['name'])
                    self.assertEqual(Path(remote).parent.name,row['slug']+'_v2')
                else:
                    self.assertEqual(p.parent, v.LIBRARY)
                    self.assertEqual(Path(remote).name,p.name)
                self.assertRegex(sha,r'^[0-9a-f]{64}$')
                self.assertNotIn(sha,hashes)
                hashes.add(sha)
        with self.assertRaises(ValueError):
            self.app.command({'cmd':'download','name':'../bad'})

    def test_mygo_pairs(self):
        rows = [r for r in self.app.catalog()['catalog'] if r['category']=='MyGO']
        self.assertEqual([r['slug'] for r in rows], ['Tomori','Anon','Rana','Soyo0','Soyo1','Taki'])
        for row in rows:
            model,index = v.online_files(row['name'])
            self.assertEqual(model.suffix,'.pth')
            self.assertEqual(index,model.with_suffix('.index'))
            self.assertTrue(v.FILES[model][0].endswith(row['slug']+'_v2.pth'))
            self.assertTrue(v.FILES[index][0].endswith(row['slug']+'_v2_v2.index'))
            self.assertTrue(row['paired'])

    def test_download_is_exclusive_and_cancellable(self):
        started = threading.Event()
        def wait(path, report, stop):
            started.set()
            stop.wait(3)
        original = self.app.path
        with patch.object(v,'fetch',side_effect=wait) as get:
            state = self.app.command({'cmd':'download','name':'男声-青年'})
            self.assertEqual(state['mode'],'download')
            self.assertTrue(started.wait(1))
            with self.assertRaises(ValueError):
                self.app.command({'cmd':'engine','method':'自动','strength':40})
            with self.assertRaises(ValueError):
                self.app.command({'cmd':'download','name':'demo'})
            self.app.command({'cmd':'stop'})
            for _ in range(100):
                if not self.app.mode:
                    break
                time.sleep(.01)
            self.assertEqual(self.app.mode,'')
            self.assertEqual(get.call_count,1)
            self.assertEqual(self.app.path,original)

    def test_settings_round_trip(self):
        self.app.command({'cmd':'engine','method':'自相关','strength':0})
        saved = glass.Session()
        self.assertEqual((saved.method,saved.strength),('自相关',0))
        for method,strength in [('bad',10),('自动',-1),('自动',101)]:
            with self.assertRaises(ValueError):
                saved.command(dict(cmd='engine',method=method,strength=strength))
        self.assertEqual(json.loads(v.PREF.read_text('utf8'))['strength'],0)

    def test_private_index_is_opt_in(self):
        p = self.folder/'example.pth'
        idx = p.with_suffix('.index')
        idx.touch()
        self.assertIsNone(v.paired_index(p,{}))
        binding = {str(p):str(idx)}
        self.assertEqual(v.paired_index(p,binding),idx)
        self.assertIsNone(v.paired_index(p.with_name('another.pth'),binding))

    def test_library_refresh_add_select_remove(self):
        library = self.folder/'library'
        library.mkdir()
        self.enterContext(patch.object(v,'LIBRARY',library))
        self.enterContext(patch.object(v,'DEMO',self.folder/'demo.pth'))
        self.app.path = v.DEMO
        self.assertEqual(self.app.catalog()['local'],[])
        p = library/'女声-御姐音.pth'
        idx = p.with_suffix('.index')
        for file in (p,idx,library/'unrelated.index',library/'copy.pth.part',
                     library/'G_100.pth',library/'D_100.pth',library/'voice.zip'):
            file.write_bytes(b'fixture')
        with patch.object(v,'RVC') as load,patch.object(v,'fetch') as fetch:
            rows=self.app.command(dict(cmd='catalog'))['local']
            load.assert_not_called()
            fetch.assert_not_called()
        self.assertEqual(len(rows),1)
        self.assertTrue(rows[0]['custom'])
        self.assertEqual(rows[0]['index'],idx.name)
        self.assertEqual(self.app.path,v.DEMO)
        d=self.app.command(dict(cmd='use_voice',version=rows[0]['version']))
        self.assertEqual((self.app.path,d['model'],d['index']),(p,p.name,idx.name))
        self.assertEqual(v.paired_index(p,{str(p):str(library/'other.index')}),library/'other.index')
        idx.unlink()
        self.assertFalse(self.app.catalog()['local'][0]['index'])
        p.unlink()
        self.assertFalse(self.app.catalog()['local'])
        with self.assertRaisesRegex(ValueError,'刷新音色'):
            self.app.command(dict(cmd='use_voice',version=rows[0]['version']))

    def test_library_subfolders_do_not_shadow_each_other(self):
        library = self.folder/'library'
        self.enterContext(patch.object(v,'LIBRARY',library))
        for folder in ('A','B'):
            path=library/folder/'同名.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'voice')
        (library/'B'/'同名.index').write_bytes(b'index')
        rows=[r for r in self.app.catalog()['local'] if r['custom']]
        self.assertEqual({r['folder'] for r in rows},{'A','B'})
        for row in rows:
            self.app.command(dict(cmd='use_voice',version=row['version']))
            self.assertEqual(self.app.path,library/row['folder']/'同名.pt')
            self.assertEqual(bool(self.app.state()['index']),row['folder']=='B')
            selected=[r for r in self.app.catalog()['local'] if r['selected']]
            self.assertEqual([r['version'] for r in selected],[row['version']])
        with self.assertRaises(ValueError):
            self.app.command(dict(cmd='use_voice',version='../outside.pth'))

    def test_pack_missing_receipt_is_not_treated_as_a_custom_voice(self):
        library=self.folder/'library'
        pack=v.VoicePack(library,'测试',dict(category='角色',archive=['test-jp 100 epochs 48k v2.zip',123,'hash']))
        pack.folder.mkdir(parents=True)
        pack.model.write_bytes(b'partial')
        with patch.object(v,'LIBRARY',library),patch.dict(v.PACK_FILES,{p:pack for p in pack.files}):
            self.assertNotIn(pack.model,v.local_voices(pack.model,self.folder/'trained').values())

    def test_pitch_presets(self):
        raw = np.array([0.,100.,210.],dtype='f')
        for shift in (-8,0,8):
            notes, hz = v.f0_track(None,3,shift,lambda *_:raw)
            self.assertEqual(notes[0],1)
            self.assertAlmostEqual(hz[-1],210*2**(shift/12),places=3)
            self.assertEqual(hz[0],0)

    def test_flat_and_ivf_retrieval(self):
        import torch
        rng = np.random.default_rng(31)
        idx = self.folder/'我的音色.index'
        for rows in (24,2050):
            bank = rng.standard_normal((rows,768),dtype='float32')
            retrieval.build(idx,[bank])
            with self.assertRaisesRegex(ValueError,'256'):
                retrieval.Retriever(idx,256,40)
            r = retrieval.Retriever(idx,768,50)
            exact = torch.from_numpy(bank[:3])[None]
            torch.testing.assert_close(r.blend(exact),exact,atol=.001,rtol=1e-4)
            novel = torch.zeros_like(exact)
            changed = r.blend(novel)
            self.assertTrue(torch.isfinite(changed).all() and changed.abs().max()>0)

    def test_reject_unrecognized_index(self):
        idx = self.folder/'bad.index'
        idx.write_bytes(b'not a FAISS index')
        with self.assertRaisesRegex(ValueError,'FAISS'):
            retrieval.Retriever(idx,768,40)

    @unittest.skipUnless(os.getenv('RVC_GPU_TEST')=='1','requires local RVC weights and CUDA')
    def test_gan_stop_resume_and_export(self):
        import full_training
        import torch
        p = self.folder/'probe.wav'
        t = np.arange(48000*10)/48000
        phase = 2*np.pi*184*t + 15*np.sin(t*4)
        sf.write(p,sum(.18/i*np.sin(i*phase) for i in range(1,7)),48000)
        stop = threading.Event()
        def report(msg):
            if '1 / 3 步' in msg:
                stop.set()
        with self.assertRaises(training.Cancelled):
            full_training.train([p],'测试',1,report,stop,self.folder)
        self.assertFalse(list(self.folder.glob('*.pth')))
        stop.clear()
        out = full_training.train([p],'测试',1,print,stop,self.folder,resume=True)
        ck = torch.load(out, map_location='cpu',weights_only=True)
        self.assertEqual(ck['version'],'v2')
        self.assertIn('3 steps',ck['info'])
        self.assertTrue(out.with_suffix('.index').is_file())
        self.assertFalse(list(self.folder.glob('*.part')))
