import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('kernel_contract_audit.py')
FMA = ' v_fma_f32 v1, v2, v3, v4 // 0000: ABCD\n'
ADD = ' v_add_f32_dpp v0, v1, v2 row_xmask:1\n'
ISA = '0000 <ref>:\n' + FMA + ADD + '0020 <other>:\n' + FMA


class Audit(unittest.TestCase):
    def compare(self, candidate, code, *args):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            a, b = (Path(directory) / name for name in ('a', 'b'))
            a.write_text(ISA)
            b.write_text(candidate)
            proc = subprocess.run([sys.executable, SCRIPT, a, b, *args],
                                  text=True, capture_output=True, timeout=10)
            self.assertEqual(proc.returncode, code, proc.stderr)
            self.assertIn('UNVERIFIED', proc.stdout + proc.stderr)
            if code != 2:
                result = json.loads(proc.stdout)
                self.assertEqual(result['first_difference'] is None, code == 0)
                self.assertEqual(result['reference'], {'v_fma_f32': 1, 'v_add_f32_dpp': 1})

    def test_trace(self):
        self.compare('new:\n' + FMA + ADD, 0, '--symbol', 'ref', '--candidate-symbol', 'new')
        for changed in (ISA.replace('fma', 'mul'), ISA.replace('mask:1', 'mask:2'),
                        ISA.replace(FMA + ADD, ADD + FMA), ISA.replace(ADD, '')):
            self.compare(changed, 1, '--symbol', 'ref')

    def test_scalar_and_dual(self):
        from kernel_contract_audit import trace
        source = ('s_fmamk_f32 s0, s1, 1.0, s2\n'
                  'v_dual_fmac_f32 v0, v1, v2 :: v_dual_fmac_f32 v3, v4, v5')
        self.assertEqual([x.split()[0] for x in trace(source, None)],
                         ['s_fmamk_f32', 'v_dual_fmac_f32', 'v_dual_fmac_f32'])

    def test_inconclusive(self):
        self.compare(ISA, 2)
        for invalid in ('', 'ref:\ns_endpgm', ISA.replace('ref', 'wrong'), ISA + ISA):
            self.compare(invalid, 2, '--symbol', 'ref')


if __name__ == '__main__':
    unittest.main()
