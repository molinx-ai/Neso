"""Private connection descriptor and shared wire helpers."""
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit
from .private import read_private,write_private


def wire(value):return value.model_dump(mode='json',by_alias=True,exclude_none=True)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_modules(modules):
    if (not isinstance(modules, list) or
            not (len(modules) == 1 or modules in (
                ['rgbd-grounding', 'triangulation'], ['triangulation', 'rgbd-grounding']))):
        raise ValueError('Enable exactly one robot capability plugin or the RGBD/triangulation pair')


def validate(data,*,mcp_url=None):
    required={'schema','pipeline','state_dir','session_id','mcp_url','mcp_token','modules','options','task'}
    optional={'startup_timeout','shutdown_timeout','tool_timeout'}
    if mcp_url is not None or not isinstance(data,dict) or not required<=data.keys() or set(data)-required-optional:
        raise ValueError('Invalid robot capability descriptor fields')
    data=dict(data)
    if data['schema'] != 'robot-capabilities-v1' or data['pipeline']!='robot-capabilities':raise ValueError('Wrong descriptor schema/pipeline')
    validate_modules(data['modules'])
    if any(not isinstance(x,str) or not re.fullmatch('[a-z][a-z0-9_-]{0,63}',x) for x in data['modules']):raise ValueError('Unsafe capability ID')
    if len({x.replace('-', '_') for x in data['modules']}) != len(data['modules']):raise ValueError('Capability module ID collision')
    if not isinstance(data['options'],dict) or set(data['options'])-set(data['modules']):raise ValueError('Options refer to a disabled module')
    if any(not isinstance(v,dict) for v in data['options'].values()):raise ValueError('Each module options value must be an object')
    if not isinstance(data['task'],dict) or set(data['task'])-{'suite','task_name','instruction','init_state','environment'}:raise ValueError('Invalid public task context')
    if 'environment' in data['task'] and data['task']['environment'] not in ('libero','robodojo'):raise ValueError('Invalid task environment')
    if not isinstance(data['state_dir'],str) or not Path(data['state_dir']).is_absolute():raise ValueError('state_dir must be absolute')
    if not isinstance(data['session_id'],str) or not re.fullmatch('[A-Za-z0-9_-]{1,128}',data['session_id']):raise ValueError('Invalid session ID')
    url=urlsplit(data['mcp_url'])
    if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password or url.query or url.fragment:raise ValueError('Invalid MCP URL')
    token=data['mcp_token']
    if not isinstance(token,str) or not token or any(not 33<=ord(c)<=126 for c in token):raise ValueError('Invalid private MCP token')
    for key,default in [('tool_timeout',900),('startup_timeout',120),('shutdown_timeout',960)]:
        value=data.setdefault(key,default)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<=3600:raise ValueError('Invalid '+key)
    return data
