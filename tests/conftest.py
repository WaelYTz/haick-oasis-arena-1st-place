"""Put the Guardian modules and the organizers' kit (oasisdesk-arena/, not included) on the import path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "guardian"), str(ROOT / "oasisdesk-arena" / "src")]
