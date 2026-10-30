"""Dashboard tests; keep application and model imports local to this repository."""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / 'ml'), str(Path(__file__).resolve().parent)]
