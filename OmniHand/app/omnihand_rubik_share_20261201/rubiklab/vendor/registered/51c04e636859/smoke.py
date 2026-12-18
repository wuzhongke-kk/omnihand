"""Verify each zero-action full bridge before GPU admission."""
import json
from pathlib import Path
import sys
import types

cfg=json.loads(Path(sys.argv[1]).read_text())
trainer=Path(cfg['train_source'])
sys.path.insert(0,str(trainer.parent))
module=types.ModuleType('signed_long_smoke')
module.__file__=str(trainer)
ns=module.__dict__
sys.modules[module.__name__]=module
exec(compile(trainer.read_text().split('\nif audit_only:\n')[0],str(trainer),'exec'),ns)
test=ns['test']
rows=[]
for variant in [None]+([0] if test.source_info else []):
    result=ns['evaluate'](None,'zero',variant=variant)
    rows.append(result)
    ns['write']('status.json',dict(state='running',rows=rows,physics=test.physical,tail_physics=test.tail_physical))
ns['write']('status.json',dict(state='complete',rows=rows,physics=test.physical,tail_physics=test.tail_physical))
