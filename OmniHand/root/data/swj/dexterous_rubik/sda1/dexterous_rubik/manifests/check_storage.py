import json,os,shutil,sys
from pathlib import Path

data=Path('/data')
output=Path('/result')
free=shutil.disk_usage(output).free if output.is_dir() else 0
ok=(data/'omnihand_bundle.marker').is_file() and output.is_dir() and os.access(output,os.W_OK) and free>=5*2**30
print(json.dumps(dict(ok=ok,free_bytes=free,scope='isolated portable bundle')))
sys.exit(0 if ok else 1)
