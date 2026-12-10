import pathlib
import tempfile
import unittest
from unittest.mock import patch
from cinemarestore.external_engines import build_command
from cinemarestore.dialogue_guidance import make_guidance,write_srt

class AdapterTests(unittest.TestCase):
    def test_seed(self):
        cmd=build_command('seedvr2','input.mp4','out.mp4','/usr/bin/python3','/tmp/seed')
        self.assertIn('--temporal_overlap',cmd)
        self.assertIn('--resolution',cmd)
    def test_flash(self):
        with patch('cinemarestore.external_engines.dimensions',return_value=(640,384)):
            cmd=build_command('flashvsr_plus','input.mp4','out.mp4','/usr/bin/python3','/tmp/flash')
        self.assertEqual(cmd[cmd.index('--height')+1],'768')
        self.assertEqual(cmd[cmd.index('--width')+1],'1280')
    def test_flash_rejects_nonmultiple(self):
        with patch('cinemarestore.external_engines.dimensions',return_value=(640,360)):
            with self.assertRaises(ValueError):build_command('flashvsr_plus','in','out','/usr/bin/python','/tmp')
    def test_realbasic(self):
        cmd=build_command('realbasicvsr','input.mp4','out.mp4','/usr/bin/python3','/tmp/real',checkpoint='/tmp/x.pth')
        self.assertIn('inference_realbasicvsr.py',cmd[1])
    def test_unknown(self):
        with self.assertRaises(ValueError):build_command('bad','in','out','/usr/bin/python','/tmp')
    def test_dialogue(self):
        data=make_guidance([{'start':1,'end':2,'text':'This is a test','audio':{'rms':0.1}}],[])
        self.assertEqual(data['segments'][0]['delivery_cue'],'energetic')
        self.assertTrue(data['segments'][0]['restoration']['preserve_lips'])
    def test_srt(self):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'a.srt';write_srt([{'start':1.2,'end':3.4,'text':'سلام دنیا'}],p)
            self.assertIn('00:00:01,200 --> 00:00:03,400',p.read_text())
            self.assertIn('سلام دنیا',p.read_text())

if __name__=='__main__':unittest.main()
