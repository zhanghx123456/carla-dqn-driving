"""Compatibility entry point for the local launcher."""
import runpy
import sys
from pathlib import Path
if __name__ == '__main__':
    sys.argv.insert(1, 'drive')
    runpy.run_path(str(Path(__file__).with_name('launch.py')),run_name='__main__')
