"""Connection tests with local streams, without opening the microphone."""
from io import StringIO, BytesIO
import json
import unittest
from unittest.mock import Mock, patch
import desktop
import glass

class ConnectionTests(unittest.TestCase):
    def test_pipe(self):
        proc=Mock(stdout=StringIO('{"cmd":"init","id":1}\n{"cmd":"state","id":2}\n'),stdin=StringIO())
        proc.wait.return_value=0
        app=Mock()
        app.command.side_effect=[{'model':'示例.pth'},{'mode':''}]
        with patch.object(desktop,'log'):
            desktop.serve(proc,app)
        data=[json.loads(x) for x in proc.stdin.getvalue().splitlines()]
        self.assertEqual(data,[dict(id=1,data={'model':'示例.pth'}),dict(id=2,data={'mode':''})])

    def test_missing_window(self):
        with self.assertRaises(RuntimeError):
            desktop.serve(Mock(stdout=StringIO('')),Mock())

    def post(self,cmd,key='good'):
        req=object.__new__(glass.Bridge)
        req.path='/api'
        req.server=Mock(origin='http://127.0.0.1:1234',key='good')
        body=json.dumps(dict(cmd=cmd)).encode()
        req.rfile=BytesIO(body)
        req.headers={'Content-Length':str(len(body)),'Origin':req.server.origin,'X-Key':key}
        req.reply,req.send_error=Mock(),Mock()
        req.do_POST()
        return req

    def test_wrong_session(self):
        req=self.post('live','stale')
        req.send_error.assert_called_once_with(403)
        req.server.session.command.assert_not_called()

    def test_close_stops_sound(self):
        req=self.post('close')
        req.server.session.stop.set.assert_called_once()
        self.assertIsNotNone(req.server.closing)
        self.assertIsNone(self.post('state').server.closing)
