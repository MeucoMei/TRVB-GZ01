"""Read-only archive integrity validation."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
m=json.loads((root/'PACKAGE_MANIFEST.json').read_text())['sha256']
bad=[f for f,h in m.items() if not (root/f).is_file() or hashlib.sha256((root/f).read_bytes()).hexdigest()!=h]
print(json.dumps({'status':'PASS' if not bad else 'FAIL','checked':len(m),'bad':bad},indent=2))
raise SystemExit(bool(bad))
