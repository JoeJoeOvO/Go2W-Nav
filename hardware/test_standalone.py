"""Check independence at the repository boundary. No SSH or hardware access."""
from pathlib import Path
from unittest import TestCase
import hashlib
import struct
import subprocess

import orin_receive
from localization import synthetic

BASE = Path(__file__).resolve().parent


class StandaloneTests(TestCase):
    def test_sources(self):
        root = BASE/'third_party'
        tracked=set()
        for line in (root/'dds/SHA256SUMS').read_text().splitlines():
            digest, name = line.split('  ',1)
            self.assertEqual(hashlib.sha256((root/'dds'/name).read_bytes()).hexdigest(),digest,name)
        for line in (root/'sources.sha256').read_text().splitlines():
            digest, rel = line.split('  ',1)
            src=root/rel
            self.assertEqual(src.resolve(),src)
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(),digest,rel)
            tracked.add(src)
        files={p for p in root.glob('*/*') if p.is_file()}
        files.update(p for p in root.glob('*/*/**/*') if p.is_file())
        self.assertEqual({p for p in files if p.parent != root/'dds'},tracked)

    def test_deployment_paths(self):
        for folder in (BASE,BASE/'localization'):
            for p in folder.iterdir():
                if p.suffix not in ('.bash','.sh','.py','.cpp') or p.name.startswith('test_'):
                    continue
                text=p.read_text()
                for name in ('cyclonedds_ws','go2w_mid360_ws','/home/joey/','/home/unitree/Go2W-Parkour/localization/fastlio'):
                    self.assertNotIn(name,text,p.name)

    def test_no_implicit_live_diagnostic(self):
        result = subprocess.run(['bash',str(BASE/'localization/run.bash'),
                                 'static_diagnostic','127.0.0.1','127.0.0.2'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('已拒绝', result.stderr)

    def test_synthetic_packets(self):
        payload=b''.join(synthetic.room_point(i) for i in range(96))
        for is_imu,data in [(False,payload),(True,struct.pack('<6f',0,0,0,0,0,1))]:
            packet=synthetic.packet(synthetic.START,data,is_imu)
            port=orin_receive.PORTS[int(is_imu)]
            self.assertEqual(orin_receive.classify(packet,port),'verified')
            packet[-1]^=1
            self.assertEqual(orin_receive.classify(packet,port),'CRC不符')
