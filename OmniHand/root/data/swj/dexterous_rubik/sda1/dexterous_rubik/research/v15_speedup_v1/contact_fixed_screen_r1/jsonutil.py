"""JSON summaries must tolerate vector-environment terminal diagnostics."""
import json
import numpy as np
def normalize(value):
 if isinstance(value,dict):return {str(k):normalize(v) for k,v in value.items() if k!='terminal_observation'}
 if isinstance(value,(list,tuple)):return [normalize(v) for v in value]
 if isinstance(value,np.ndarray):return value.tolist()
 if isinstance(value,np.generic):return value.item()
 return value
def dumps(value,**kwargs):return json.dumps(normalize(value),**kwargs)
