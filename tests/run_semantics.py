"""Run preserved historical tests with the relocated evaluator import path."""
import sys, unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'training')]
if __name__=='__main__':
    suite=unittest.defaultTestLoader.discover(str(root/'tests'),pattern='test_semantics.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
