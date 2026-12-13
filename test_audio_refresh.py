"""Device changes and RVC audio paths, without opening hardware streams."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import glass
import voice_studio as v


class DeviceTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(v,'PREF',Path(temp)/'settings.json'))
        self.terminate = self.enterContext(patch.object(v.sd,'_terminate'))
        self.initialize = self.enterContext(patch.object(v.sd,'_initialize'))
        self.devices = self.enterContext(patch.object(v,'devices'))
        self.devices.return_value = ({'Mic':dict(index=1)},{'Phones':dict(index=2)})
        self.app = glass.Session()

    def test_hotplug_rebuilds_ids_preserves_choices_and_clip(self):
        clip = self.app.clip = (16000,np.ones(64000,'f'))
        self.app.cfg['speed'] = '稳定'
        self.devices.return_value = (
            {'Mic':dict(index=3),'CABLE Output':dict(index=1)},
            {'New phones':dict(index=2),'Phones':dict(index=4),'CABLE Input':dict(index=5)})
        d = self.app.command(dict(cmd='refresh'))
        self.terminate.assert_called_once()
        self.initialize.assert_called_once()
        self.assertIs(self.app.clip,clip)
        self.assertEqual(d['options']['mic'],['Mic'])
        self.assertEqual(d['options']['speaker'],['New phones','Phones'])
        self.assertEqual(d['cfg']['speaker'],'Phones')
        self.assertEqual(d['cfg']['wire'],'CABLE Input')
        self.assertEqual(d['cfg']['speed'],'稳定')
        self.assertEqual(self.app.choices['speaker']['Phones']['index'],4)
        self.assertEqual(self.app.choices['mic']['Mic']['index'],3)
        self.app.command(dict(cmd='save',cfg=dict(d['cfg'],speaker='New phones'),params=d['params']))
        self.assertEqual(glass.Session().cfg['speaker'],'New phones')

    def test_removal_never_routes_to_another_device(self):
        self.app.save()
        self.devices.return_value = ({'Webcam':dict(index=1)},{'Speakers':dict(index=2)})
        for cfg in (self.app.command(dict(cmd='refresh'))['cfg'],glass.Session().cfg):
            self.assertEqual((cfg['mic'],cfg['speaker']),('',''))
            with self.assertRaisesRegex(ValueError,'刷新设备'):
                self.app.command(dict(cmd='preview',cfg=cfg,params=self.app.params))

    def test_busy_or_failed_refresh(self):
        for mode in ('live','monitor','preview','replay','train','download'):
            self.app.mode = mode
            with self.assertRaisesRegex(ValueError,'停止'):
                self.app.command(dict(cmd='refresh'))
        self.terminate.assert_not_called()
        self.app.mode = ''
        self.initialize.side_effect = v.sd.PortAudioError('offline')
        d = self.app.command(dict(cmd='refresh'))
        self.assertIn('刷新失败',d['error'])
        self.assertFalse(d['options']['speaker'])
        self.initialize.side_effect = None
        with patch.object(v.sd,'_initialized',0):
            self.assertEqual(self.app.command(dict(cmd='refresh'))['options']['speaker'],['Phones'])
        self.terminate.assert_called_once()

    def test_missing_selected_voice_does_not_substitute_demo(self):
        path = v.PREF.parent/'missing.pth'
        v.PREF.write_text(json.dumps(dict(path=str(path),effect='RVC')),'utf8')
        app = glass.Session()
        self.assertEqual(app.path,path)
        self.assertFalse(app.state()['model'])
        self.assertEqual(app.state()['missing_voice'],path.name)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.voice = (.09*np.sin(2*np.pi*180*np.arange(64000)/16000)).astype('f')
        self.model = SimpleNamespace(sr=40000,label='RVC v2',has_pitch=True)

    def test_mono_input_keeps_inverted_or_single_channels(self):
        x = self.voice[:1600]
        for channels in ([x],[x,x],[x,-x],[x,x*0],[x*0,x]):
            np.testing.assert_allclose(v.mic_mono(np.stack(channels,1)),x)

    def test_whole_clip_replay_reuses_raw_audio_without_mic(self):
        app = SimpleNamespace(clip=(16000,self.voice.copy()),params=(8,100,-56),
                              stop=threading.Event(),report=Mock())
        self.model.convert = Mock(return_value=np.full(192000,.25,'f'))
        sink = dict(name='Phones',index=2,max_output_channels=2,default_samplerate=44100)
        path = Path(__file__)
        with patch.object(v,'HUB',path),patch.object(v,'load_model',return_value=('key',self.model)), \
                patch.object(v.sd,'InputStream') as mic,patch.object(v.sd,'OutputStream') as output, \
                patch.object(v.sd,'query_devices',return_value=[]),patch.object(v.sd,'query_hostapis'):
            v.run_audio(app,None,sink,'RVC',path,100,True,replay=True)
        mic.assert_not_called()
        self.model.convert.assert_called_once()
        call = self.model.convert.call_args
        self.assertEqual((len(call.args[0]),call.args[1],call.kwargs['streaming']),(76800,8,False))
        writes = output.return_value.__enter__.return_value.write.call_args_list
        audio = np.concatenate([w.args[0] for w in writes])
        self.assertEqual(audio.shape,(44100*4,2))
        np.testing.assert_allclose(audio[100:-100],.25,atol=.001)
        np.testing.assert_array_equal(app.clip[1],self.voice)
        self.assertIn(path.stem,app.report.call_args.args[0])

    def test_live_synthesis_preserves_bandwidth_above_mic_nyquist(self):
        # A 16 kHz headset mic must not force generated 40 kHz speech
        # through another 16 kHz conversion before playback at 48 kHz.
        tone = (.1*np.sin(2*np.pi*10000*np.arange(24000)/40000)).astype('f')
        self.model.convert = Mock(return_value=tone)
        for ms in (80,100,160):
            changer = v.Changer(self.model,16000,ms,'RVC',48000)
            y = changer.process(self.voice[:changer.n],(8,90,-56))
            self.assertEqual(len(y),48*ms)
            dominant = np.argmax(np.abs(np.fft.rfft(y))) * 48000/len(y)
            self.assertAlmostEqual(dominant,10000,delta=20)
            self.assertTrue(self.model.convert.call_args.kwargs['streaming'])

    def test_gate_silence_and_failed_generation_are_distinct(self):
        self.model.convert = Mock(return_value=np.zeros(192000,'f'))
        changer = v.Changer(self.model,16000,100,'RVC')
        with self.assertRaisesRegex(ValueError,'门限'):
            changer.preview(self.voice*.001,(0,90,-56))
        self.model.convert.assert_not_called()
        with self.assertRaisesRegex(ValueError,'RVC'):
            changer.preview(self.voice,(0,90,-56))


if __name__=='__main__':
    unittest.main()
