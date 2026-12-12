"""Offline regression tests. No hardware audio is captured or played."""
import hashlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import voice_studio as v


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.p = self.folder / 'models' / 'test.bin'
        self.p.parent.mkdir()
        self.data = bytes(range(256))*2500
        self.part = self.p.with_suffix('.bin.part')
        self.stop = threading.Event()
        self.enterContext(patch.object(v,'download_folders',return_value=[self.folder]))
        self.enterContext(patch.dict(v.FILES,{self.p:('test.bin',hashlib.sha256(self.data).hexdigest())}))

    def fetch(self, reply, report=lambda msg: None):
        with patch.object(v,'urlopen',return_value=reply) as op:
            v.fetch(self.p,report,self.stop)
            return op

    def response(self,start):
        reply = io.BytesIO(self.data[start:])
        reply.status = 206 if start else 200
        reply.headers = {'Content-Length':str(len(self.data)-start),
                         'Content-Range':f'bytes {start}-{len(self.data)-1}/{len(self.data)}'}
        return reply

    def test_cancel_resume(self):
        def cancel(msg):
            if 'MB' in msg:
                self.stop.set()
        self.fetch(self.response(0),cancel)
        self.assertFalse(self.p.exists())
        n = self.part.stat().st_size
        self.assertTrue(0<n<len(self.data))
        self.stop.clear()
        op = self.fetch(self.response(n))
        self.assertEqual(op.call_args.args[0].get_header('Range'),f'bytes={n}-')
        self.assertEqual(self.p.read_bytes(),self.data)

    def test_ignored_range(self):
        self.part.write_bytes(b'ab')
        self.fetch(self.response(0))
        self.assertEqual(self.p.read_bytes(),self.data)

    def test_reject_bad_range_and_digest(self):
        self.part.write_bytes(b'ab')
        with self.assertRaises(ValueError):
            self.fetch(self.response(3))
        self.assertEqual(self.part.read_bytes(),b'ab')
        with self.assertRaises(ValueError):
            self.fetch(self.response(2))
        self.assertFalse(self.p.exists())

    def test_import_numbered_copy(self):
        (self.folder/'test.bin').write_bytes(b'wrong')
        (self.folder/'test (1).bin').write_bytes(self.data)
        self.fetch(None).assert_not_called()
        self.assertEqual(self.p.read_bytes(),self.data)

    def test_resume_from_second_source(self):
        self.part.write_bytes(self.data[:64])
        with patch.object(v,'urlopen',side_effect=[OSError('disconnected'),self.response(64)]) as op:
            v.fetch(self.p,lambda msg:None,self.stop)
        self.assertEqual([c.args[0].full_url for c in op.call_args_list],
                         [base+'test.bin' for _,base in v.SOURCES])
        self.assertEqual(op.call_args.args[0].get_header('Range'),'bytes=64-')
        self.assertEqual(self.p.read_bytes(),self.data)

    def test_invalid_mirror(self):
        bad = self.response(0)
        bad.write(b'corrupted')
        bad.seek(0)
        with patch.object(v,'urlopen',side_effect=[bad,self.response(0)]):
            v.fetch(self.p,lambda msg:None,self.stop)
        self.assertEqual(self.p.read_bytes(),self.data)

    def test_html_is_not_a_model(self):
        replies = [self.response(0) for _ in v.SOURCES]
        for res in replies:
            res.headers['Content-Type'] = 'text/html'
        with patch.object(v,'urlopen',side_effect=replies), self.assertRaises(v.DownloadError):
            v.fetch(self.p,lambda msg:None,self.stop)
        self.assertFalse(self.p.exists() or self.part.exists())

    def test_setup_preserves_custom_voice_and_skips_installer(self):
        self.p.write_bytes(self.data)
        with patch.object(v.Studio,'install_driver') as install, patch.object(v.Studio,'download') as download:
            app = object.__new__(v.Studio)
            app.wires = {'CABLE Input':{}}
            app.path = self.p
            app.setup()
            install.assert_not_called()
            download.assert_called_once_with(self.p)
            app.wires = {}
            app.path = self.folder/'absent.pth'
            app.setup()
            install.assert_called_once()
            download.assert_called_with(v.DEMO)

    def test_reject_unknown_installer(self):
        exe = self.folder/'VBCABLE_Setup_x64.exe'
        exe.write_bytes(b'unknown')
        with patch.object(v,'INSTALLER',exe), patch.object(v.messagebox,'askyesno',return_value=False), \
                patch.object(v.os,'startfile',create=True) as run:
            self.assertFalse(v.verified_installer())
            v.Studio.install_driver(None)
            run.assert_not_called()

    def test_setup_checks_stream_without_opening_devices(self):
        app = SimpleNamespace(stop=self.stop,report=lambda msg:None,events=v.queue.SimpleQueue())
        model = SimpleNamespace(sr=16000,label='test',convert=lambda x,*a,**kw:x)
        with patch.object(v,'fetch'),patch.object(v,'load_model',return_value=('key',model)), \
                patch.object(v.sd,'InputStream') as mic,patch.object(v.sd,'OutputStream') as sink:
            v.prepare_model(app,v.DEMO)
            self.assertEqual(app.events.get_nowait(),('ready',(v.DEMO,'test')))
            model.convert = lambda x,*a,**kw:np.zeros_like(x)
            with self.assertRaises(ValueError):
                v.prepare_model(app,v.DEMO)
            self.assertTrue(app.events.empty())
            mic.assert_not_called()
            sink.assert_not_called()


class TestAudio(unittest.TestCase):
    def setUp(self):
        self.app = SimpleNamespace(report=lambda msg:None,stop=threading.Event(),clip=None,
                                   muted=False,mute_epoch=0, params=(4,90,-56))
        self.mic = dict(index=0,name='Test Mic',default_samplerate=48000,max_input_channels=2)
        self.sink = dict(index=1,name='Headphones',default_samplerate=44100,max_output_channels=2)
        self.wire = dict(self.sink,name='CABLE Input (VB-Audio Virtual Cable)')

    def test_replay_does_not_open_mic(self):
        with patch.object(v.sd,'InputStream') as inp, patch.object(v.sd,'OutputStream') as out:
            tone = .2*np.sin(np.arange(960)*2*np.pi*200/48000)
            inp.return_value.__enter__.return_value.read.return_value = (np.stack([tone,tone],1).astype('f'),False)
            player = out.return_value.__enter__.return_value
            v.run_audio(self.app,self.mic,self.sink,'明亮',None,100,True)
            original = self.app.clip[1].copy()
            audio = np.concatenate([x.args[0] for x in player.write.call_args_list])
            self.assertEqual(audio.shape,(44100*4,2))
            inp.reset_mock()
            player.reset_mock()
            self.app.params = (-4,90,-56)
            v.run_audio(self.app,self.mic,self.sink,'低沉',None,100,True,replay=True)
            inp.assert_not_called()
            changed = np.concatenate([x.args[0] for x in player.write.call_args_list])
            self.assertFalse(np.allclose(audio,changed))
            np.testing.assert_array_equal(self.app.clip[1],original)

    def test_no_accidental_routing(self):
        for sink,preview,monitor in [(self.sink,False,False),(self.wire,True,False),(self.wire,False,True)]:
            with self.assertRaises(ValueError):
                v.run_audio(self.app,self.mic,sink,'机甲',None,100,preview,monitor=monitor)

    def test_stalled_capture_reopens_same_mic(self):
        from unittest.mock import MagicMock
        first,second = MagicMock(),MagicMock()
        first.__enter__.return_value.active = False
        def restart(*args):
            self.app.stop.set()
            return second
        second.__enter__.side_effect = restart
        devices = [dict(self.mic,index=4,hostapi=0),dict(self.mic,index=5,hostapi=0,name='Other Mic')]
        with patch.object(v.sd,'query_devices',return_value=devices), \
             patch.object(v.sd,'query_hostapis',return_value=[{'name':'DirectSound'}]), \
             patch.object(v.sd,'InputStream',side_effect=[first,second]) as mic, \
             patch.object(v.sd,'OutputStream'):
            v.run_audio(self.app,self.mic,self.wire,'明亮',None,100,False)
        self.assertEqual([call.kwargs['device'] for call in mic.call_args_list],[0,4])
        first.__exit__.assert_called_once()
        second.__exit__.assert_called_once()

    def test_stream_constructor_failure_retries(self):
        from unittest.mock import MagicMock
        stream = MagicMock()
        stream.__enter__.side_effect = lambda *args: self.app.stop.set()
        with patch.object(v.sd,'InputStream',side_effect=[v.sd.PortAudioError('busy'),stream]) as mic, \
             patch.object(v.sd,'OutputStream'):
            v.run_audio(self.app,self.mic,self.wire,'明亮',None,100,False)
        self.assertEqual(mic.call_count,2)

    def test_monitor_and_mute(self):
        for monitor in (True,False):
            self.app.stop.clear()
            self.app.params = (0,180,-75)
            sink = self.sink if monitor else self.wire
            with patch.object(v.sd,'InputStream') as inp, patch.object(v.sd,'OutputStream') as out:
                calls = [0]
                samples = []
                def schedule():
                    calls[0] += 1
                    if calls[0] in (4,7):
                        v.Studio.toggle_mute(self.app)
                    playback = out.call_args.kwargs['callback']
                    result = np.empty((882,2),'f')
                    playback(result,882,None,None)
                    samples.append(float(abs(result).max()))
                    if calls[0]==10:
                        self.app.stop.set()
                    inp.call_args.kwargs['callback'](np.ones((960,2),'f'),960,None,None)
                self.app.mute = SimpleNamespace(configure=lambda **kw:None)
                from queue import Queue
                class Incoming(Queue):
                    def get(self,*args,**kwargs):
                        schedule()
                        return super().get(*args,**kwargs)
                with patch.object(v.queue,'Queue',side_effect=[Incoming(2),Queue(3)]):
                    v.run_audio(self.app,self.mic,sink,'原声',None,100,False,monitor=monitor)
                self.assertTrue(samples[2]>.15 and samples[-1]>.15)
                self.assertEqual(samples[3:7],[0.,0.,0.,0.])
                self.assertLessEqual(max(samples),.231 if monitor else .98)
                out.return_value.__enter__.return_value.abort.assert_called_once()

if __name__=='__main__':
    unittest.main()
