"""Small non-destructive checks; not a scientific validation suite."""
from pathlib import Path
import ast
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'core'))
sys.path.insert(0, str(ROOT / 'simulations/models'))

class SourceChecks(unittest.TestCase):
    def test_python_syntax(self):
        files = [p for d in ('core', 'simulations', 'fmri', 'examples') for p in (ROOT/d).rglob('*.py')]
        self.assertGreater(len(files), 0)
        for p in files:
            ast.parse(p.read_bytes(), filename=str(p))

    def test_network_generator_and_roi_shape(self):
        import numpy as np
        from polishedsimulation_global import simulate_global_change
        from dynetworkmethod import roi_to_network
        a, labels, cp = simulate_global_change(1, .5, .2, .52, .21, .5, .2, 20, T=10)
        a = np.asarray(a)
        self.assertEqual(a.shape, (10, 20, 20))
        self.assertEqual(len(labels), 20)
        self.assertEqual(cp, [5])
        self.assertTrue(np.allclose(a, a.transpose(0, 2, 1)))
        self.assertTrue(np.allclose(np.diagonal(a, axis1=1, axis2=2), 0))
        y = np.random.default_rng(2).normal(size=(10, 4))
        self.assertEqual(np.asarray(roi_to_network(y, 3)).shape, (8, 4, 4))

if __name__ == '__main__':
    unittest.main()
