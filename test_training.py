import tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import training as t
import glass

class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.p=self.root/'录音.wav'
        self.man=t.Recordings(self.root/'data.json')
        sf.write(self.p,.2*np.sin(np.arange(44100*3)*2*np.pi*170/44100),44100)

    def test_manifest(self):
        self.assertEqual(self.man.add([self.p,self.p]),[self.p.name])
        row=t.Recordings(self.man.path).public()[0]
        self.assertTrue(row['ok'])
        self.assertNotIn('path',row)
        self.man.remove(row['id'])
        self.assertEqual(self.man.public(),[])
        self.assertTrue(self.p.exists())

    def test_bad_files(self):
        self.p.write_bytes(b'bad')
        self.assertEqual(self.man.add([self.p]),[self.p.name])

    def test_missing(self):
        self.man.add([self.p])
        self.p.rename(self.root/'moved.wav')
        self.assertFalse(self.man.public()[0]['ok'])

    def test_segments(self):
        clips=list(t.samples([self.p],threading.Event()))
        self.assertEqual(len(clips),2)
        for x,x16,p,hz,voiced in clips:
            self.assertEqual(len(x),480*len(p))
            self.assertEqual(len(x16),160*len(hz))
            self.assertAlmostEqual(np.median(hz),170,delta=2)

    def test_cancel(self):
        stop=threading.Event()
        stop.set()
        with self.assertRaises(t.Cancelled):
            list(t.samples([self.p],stop))

    def test_short_and_busy(self):
        self.man.add([self.p])
        app=glass.Session()
        with patch.object(t,'Recordings',return_value=self.man):
            with self.assertRaises(ValueError):
                app.command({'cmd':'train','steps':100})
            app.mode='live'
            with self.assertRaises(ValueError):
                app.command({'cmd':'add_audio'})

    def test_select_export(self):
        app=glass.Session()
        (self.root/'测试.pth').touch()
        with patch.object(t,'OUTPUT',self.root),patch.object(t,'Recordings',return_value=self.man):
            r=app.command({'cmd':'use_voice','version':'测试.pth'})
            self.assertEqual(r['model'],'测试.pth')
            self.assertEqual(app.path,self.root/'测试.pth')
