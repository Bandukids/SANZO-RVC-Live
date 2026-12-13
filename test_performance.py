"""Offline checks for hot model changes, stream sizes and quiet preview recovery."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy import signal

import glass
import voice_studio as v


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(v, 'PREF', root/'settings.json'))
        self.enterContext(patch.object(v, 'devices', return_value=({}, {})))
        self.enterContext(patch.object(v, 'HUB', root/'hub.bin'))
        self.enterContext(patch.object(v, 'PITCH_NET', root/'pitch.pt'))
        v.HUB.write_bytes(b'hub')
        self.enterContext(patch.dict(v.FILES, {v.HUB: ('hub', v.digest(v.HUB))}))
        app = self.app = glass.Session()
        app.path = root/'voice.pth'
        app.path.write_bytes(b'voice')
        self.index = root/'voice.index'
        self.index.write_bytes(b'index')
        app.bindings[str(app.path)] = str(self.index)

        # Run the actual index management and cache keys without loading torch.
        def init(model,path,report,method,index,strength,*,shared):
            model.device,model.v1,model.has_pitch = 'cpu',False,True
            model.graphs = {'pitch': object(), 'decoder': object()}
            model.encoder,model.predictor = object(),None
            model.set_index(index,strength,report)
        self.build = self.enterContext(patch.object(v.RVC,'__init__',autospec=True,side_effect=init))
        self.retrieve = self.enterContext(patch('retrieval.Retriever',side_effect=lambda *_:SimpleNamespace()))
        self.first = self.load()

    def load(self):
        return v.load_model(self.app,self.app.path)[1]

    def test_strength_only_and_noop_settings_keep_networks_and_index(self):
        original = self.first.retriever
        for strength in (70,70,40):
            self.app.command(dict(cmd='engine',method='自动',strength=strength))
            self.assertIs(self.load(),self.first)
            self.assertIs(self.first.retriever,original)
            self.assertEqual(original.strength,strength/100)
            self.assertIn(f'索引 {strength}%',self.app.state()['engine'])
        self.build.assert_called_once()
        self.retrieve.assert_called_once()
        self.app.strength = 0
        self.assertFalse(self.app.state()['engine'])
        self.assertIsNone(self.load().retriever)
        self.app.strength = 40
        self.assertIsNot(self.load().retriever,original)
        self.build.assert_called_once()

    def test_replace_index_and_reject_missing_manual_binding(self):
        original = self.first.retriever
        self.index.write_bytes(b'replaced index')
        self.assertIsNot(self.load().retriever,original)
        self.build.assert_called_once()
        self.index.unlink()
        with self.assertRaisesRegex(ValueError,'索引已移动'):
            self.load()

    def test_failed_reconfiguration_does_not_publish_stale_model(self):
        self.index.write_bytes(b'bad')
        self.retrieve.side_effect = ValueError('bad index')
        with self.assertRaisesRegex(ValueError,'bad index'):
            self.load()
        self.assertEqual(self.app.cache,(None,None))
        self.assertFalse(self.app.state()['engine'])

    def test_pitch_change_invalidates_only_pitch_graph(self):
        self.app.method = '自相关'
        with patch.object(v,'pitch_predictor',return_value=None) as get_pitch:
            self.assertIs(self.load(),self.first)
            get_pitch.assert_called_once()
        self.assertNotIn('pitch',self.first.graphs)
        self.assertIn('decoder',self.first.graphs)
        self.retrieve.assert_called_once()

    def test_replacement_reloads_generator_and_checks_hubert(self):
        self.app.path.write_bytes(b'replaced voice')
        self.assertIsNot(self.load(),self.first)
        self.assertEqual(self.build.call_count,2)
        v.HUB.write_bytes(b'not the expected weights')
        with self.assertRaisesRegex(ValueError,'基础模型无效'):
            self.load()
        self.assertEqual(self.app.cache,(None,None))


class StreamTests(unittest.TestCase):
    def test_filter_cache_matches_scipy_in_both_directions(self):
        rng = np.random.default_rng(13)
        for dtype in ('float32','float64'):
            x = rng.normal(size=4410).astype(dtype)
            for src,dst in [(44100,16000),(48000,16000),(40000,44100),(40000,48000)]:
                ref = signal.resample_poly(x,dst,src)
                for _ in range(2):
                    np.testing.assert_array_equal(v.resample_audio(x,src,dst),ref)

    def test_all_speeds_keep_history_output_size_and_input(self):
        self.assertEqual(v.SPEED['极速'],40)
        self.assertEqual(v.initial_choice({},'speed',v.SPEED),'均衡')
        rng = np.random.default_rng(32)
        for ms in v.SPEED.values():
            self.assertEqual(4000%ms,0)
            model = SimpleNamespace(sr=40000,convert=lambda *a,**kw:np.ones(20000,'f'))
            c = v.Changer(model,44100,ms,'RVC',48000)
            ref = v.Changer(model,44100,ms,'RVC',48000)
            history = np.zeros_like(c.hist)
            for i in range(5):
                block = rng.normal(0,.05,c.n).astype('f')
                raw = block.copy()
                chunk = ref.speech(ref.gated(raw,-55))
                history = np.concatenate((history[len(chunk):],chunk))
                out = c.process(block,(8,100,-55))
                self.assertEqual(out.shape,(48*ms,))
                self.assertTrue(np.isfinite(out).all() and abs(out).max()<=.971)
                np.testing.assert_array_equal(c.hist,history)
                np.testing.assert_array_equal(block,raw)

    def test_quiet_clip_retry_and_silence(self):
        model = SimpleNamespace(sr=16000,convert=Mock(return_value=np.full(76800,.1,'f')))
        clip = (.001*np.sin(np.arange(64000)*.07)).astype('f')
        original = clip.copy()
        with self.assertRaises(v.GateTooHigh) as ctx:
            v.Changer(model,16000,40,'RVC').preview(clip,(0,100,-55))
        model.convert.assert_not_called()
        hint = ctx.exception.suggested
        self.assertTrue(-75<hint<-55)
        y = v.Changer(model,16000,40,'RVC').preview(clip,(0,100,hint))
        self.assertEqual(len(y),len(clip))
        np.testing.assert_array_equal(clip,original)
        with self.assertRaises(v.GateTooHigh) as ctx:
            v.Changer(model,16000,40,'RVC').preview(clip*0,(0,100,-55))
        self.assertIsNone(ctx.exception.suggested)


if __name__=='__main__':
    unittest.main()
