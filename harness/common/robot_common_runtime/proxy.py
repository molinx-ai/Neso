"""Single robot upstream, shared observation identity, independent capability tools."""
import asyncio
from collections import Counter
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import MappingProxyType
import jsonschema
from mcp import types
from .config import wire,write_private,validate_modules
from .contracts import CapabilityPlugin, PluginContext
from .episode import Episode,ACTIONS,payload
from .loader import load_factory,manifests
from .observations import Observations


class RobotProxy:
    def __init__(self,remote,config,*,modules_root=None):
        validate_modules(config['modules'])
        self.remote,self.config=remote,config
        self.state=Path(config['state_dir']);self.state.mkdir(parents=True,exist_ok=True)
        self.lock=asyncio.Lock();self.catalog=None
        self.episode=Episode({})
        self.model_init = False
        self.observations=Observations(config['session_id'])
        self.plugins={};self.descriptions={};self.owners={};self.presenter=None
        self.aux_calls=[];self.counts=Counter();self.errors=[];self.sequence=0
        root=Path(modules_root) if modules_root is not None else Path(__file__).resolve().parents[1]/'modules'
        for directory,data in manifests(root,config['modules']):
            pid=data['id'];self.descriptions[pid]=data
            privileged=bool(set(data['requires'])&{'robot.state.v1','observation.depth.v1','observation.calibration.v1'})
            context=PluginContext(config['session_id'],self.state/pid,self.observations.rgb_view,
                MappingProxyType(deepcopy(config.get('task',{}))),deepcopy(config.get('options',{}).get(pid,{})),
                (lambda req=tuple(data['requires']):self.observations.declared_native_copy(req)) if privileged else None)
            plugin=load_factory(directory)(context)
            declared=set(data['tools']);actual=[x.name for x in plugin.tools()]
            if len(actual)!=len(set(actual)) or set(actual)!=declared:raise ValueError('Manifest/tool catalog mismatch: '+pid)
            for tool in actual:
                if tool in self.owners:raise ValueError('Duplicate capability tool: '+tool)
                self.owners[tool]=pid
            if data.get('native_presentation'):
                if self.presenter is not None:raise ValueError('Multiple native presentation owners')
                self.presenter=pid
            self.plugins[pid]=plugin
        self.raw_native_receipts = bool(self.descriptions) and all(d.get('raw_native_receipts', False) for d in self.descriptions.values())
        if set(config['modules'])!=set(self.plugins):raise ValueError('Module set mismatch')

    def capability_index(self):
        return {'schema':'neso-active-capabilities-v1','episode_id':self.config['session_id'],
            'observation_id':self.observations.current.observation_id if self.observations.current else None,
            'coordinate_contract':{'pixels':'raw full-image [u,v], top-left origin; tool arguments may use a declared normalized scale',
                                   'tool_coordinates':{pid:d['coordinate_contract'] for pid,d in self.descriptions.items() if 'coordinate_contract' in d},
                                   'three_dimensional':'only when provided; use the declared frame and unit'},
            'modules':[{k:d[k] for k in ('id','version','description','requires','provides','tools','skills')} for d in self.descriptions.values()],
            'action_selection':'model','initialization_owner':'model via init (once)' if self.model_init else 'EnvironmentWorker', 'automatically_executes_actions':False}

    async def validate_upstream(self,initialized):
        self.catalog=await self.remote.list_tools()
        names=[x.name for x in self.catalog.tools]
        if len(names)!=len(set(names)) or 'get_observation' not in names:raise ValueError('Invalid raw robot tool catalog')
        if set(names)&self.owners.keys():raise ValueError('Plugin/native tool collision')
        if 'reset' in names:
            raise ValueError('The environment worker owns reset')
        self.model_init = 'init' in names
        self.episode.initialized = not self.model_init
        for plugin in self.plugins.values():plugin.validate_upstream(initialized)
        write_private(self.state/'capabilities.json',self.capability_index())
        write_private(self.state/'upstream_capabilities.json',wire(self.catalog))

    async def list_tools(self,params=None):
        if self.catalog is None:self.catalog=await self.remote.list_tools()
        tools=[x.model_copy(deep=True) for x in self.catalog.tools]
        for plugin in self.plugins.values():tools.extend(plugin.tools())
        return self.catalog.model_copy(update={'tools':tools})

    def invalidate(self,*,uncertain=False):
        self.observations.invalidate()
        for pid,plugin in self.plugins.items():
            self.invalidate_plugin(pid,uncertain=uncertain)

    def invalidate_plugin(self,pid,*,uncertain=False):
        try:self.plugins[pid].invalidate(uncertain=uncertain)
        except Exception as exc:self.error(pid,'invalidate',exc)

    def error(self,pid,stage,exc):
        item={'module':pid,'stage':stage,'error_type':type(exc).__name__,'message':str(exc)}
        self.errors.append(item)
        return types.TextContent(type='text',text='Capability '+pid+' '+stage+' unavailable: '+str(exc)+'. Native action result is preserved; do not repeat a completed motion automatically.')

    def archive(self,name,args,source,result,*,owner=None):
        # The full native/plan data survives model-only formatting in this private audit.
        import os,time
        fd=os.open(self.state/'calls.jsonl',os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
        with os.fdopen(fd,'w') as f:
            f.write(json.dumps({'name':name,'arguments':args,'owner':owner,'source_result':wire(source),
                                'model_result':wire(result),'at_ns':time.time_ns()},allow_nan=False)+'\n')

    def safe_archive(self,name,args,source,result,*,owner=None):
        try:
            self.episode.record(name,args,source,forwarded=owner is None,
                info={'source_result':wire(source),'codex_result':wire(result),'owner':owner})
            self.archive(name,args,source,result,owner=owner)
        except Exception as exc:self.error('robot-common','audit',exc)

    @staticmethod
    async def finish_admitted(task):
        # Cancellation of the front connection cannot release the serialization
        # lock while an admitted action or a synchronous module is still running.
        while True:
            try:return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.done():return task.result()

    async def native_once(self,name,args,kwargs):
        task=asyncio.create_task(self.remote.call_tool(name,args,**kwargs))
        if name not in ACTIONS | {'init'}:return await task
        # Once a robot action is admitted, client cancellation cannot replay or
        # interrupt its backend execution. Owner shutdown still bounds/drains it.
        return await self.finish_admitted(task)

    async def call_tool(self,name,arguments,**kwargs):
        async with self.lock:
            args=deepcopy(arguments or {})
            allowed={x.name:x for x in (await self.list_tools()).tools}
            if name not in allowed:return self.tool_error('Unknown enabled tool: '+name)
            try:
                # Historical measurement modules validate their own schema to
                # preserve structured rejection reasons and guide lifecycle.
                owner=self.owners.get(name)
                if owner is None or not self.descriptions[owner].get('validates_arguments',False):
                    jsonschema.validate(args,allowed[name].input_schema)
            except jsonschema.ValidationError as exc:
                # Report schema constraints, never echo caller values or run a
                # plugin/native command while explaining a rejected request.
                field='.'.join(str(x) for x in exc.absolute_path) or 'arguments'
                rule=exc.validator
                if rule in {'maxItems','minItems','maxLength','minLength','type','required','enum'}:
                    detail=field+' must satisfy '+rule+'='+json.dumps(exc.validator_value)
                elif rule=='not':detail='arguments contain mutually exclusive fields; choose one input mode'
                elif rule=='additionalProperties':detail='use only the fields declared in the tool schema'
                else:detail=field+' violates '+str(rule)+'; inspect the tool input schema'
                return self.tool_error('Invalid arguments for '+name+': '+detail)
            self.counts[name]+=1;self.sequence+=1;rid='robot-'+str(self.sequence)
            if name in self.owners:
                pid=self.owners[name]
                try:
                    returned=await self.finish_admitted(asyncio.create_task(asyncio.to_thread(self.plugins[pid].call,name,args)))
                    # A module owns only its own tool presentation, never another module's output.
                    if isinstance(returned,tuple):source,result=returned
                    else:source=result=returned
                    self.safe_archive(name,args,source,result,owner=pid)
                    return result
                except Exception as exc:
                    self.error(pid,'tool',exc)
                    return self.tool_error('Capability '+pid+' failed: '+type(exc).__name__+': '+str(exc))
            if name in ACTIONS:
                if self.episode.pending_action:return self.tool_error('Previous robot action outcome unknown; call get_observation before any new action')
                self.episode.pending_action=True;self.episode.action_calls+=1
                self.invalidate()
            elif name in {'init','get_observation'}:self.invalidate()
            try:
                native=await self.native_once(name,args,kwargs)
            except BaseException:
                self.invalidate(uncertain=True)
                # Never replay a native action, including after a timeout or transport failure.
                raise
            warnings=[]
            if native.is_error:
                if name in ACTIONS or name in {'init','get_observation'}:self.invalidate(uncertain=True)
                self.safe_archive(name,args,native,native)
                return native
            if name in ACTIONS or name=='get_observation':self.episode.pending_action=False
            for pid,plugin in self.plugins.items():
                if 'robot.state.v1' in self.descriptions[pid]['requires']:
                    try:
                        declared=self.observations.declared_native_copy(self.descriptions[pid]['requires'],native)
                        plugin.native_return(name,deepcopy(args),declared,payload(declared))
                    except Exception as exc:
                        self.invalidate_plugin(pid,uncertain=True);warnings.append(self.error(pid,'native feedback',exc))
            capture=None;observation_content=[]
            try:capture=self.observations.ingest(native)
            except Exception as exc:
                self.invalidate(uncertain=True);warnings.append(self.error('robot-common','observation',exc))
            if capture is not None:
                for pid,plugin in self.plugins.items():
                    try:
                        extra=await self.finish_admitted(asyncio.create_task(asyncio.to_thread(plugin.observe)))
                        if extra is not None:
                            if not isinstance(extra,types.CallToolResult) or extra.is_error or extra.structured_content is not None:
                                raise ValueError('observe must return a successful content-only CallToolResult or None')
                            observation_content.extend(extra.content)
                    except Exception as exc:
                        self.invalidate_plugin(pid,uncertain=True);warnings.append(self.error(pid,'observation',exc))
            result=native.model_copy(deep=True)
            if self.presenter is not None:
                pid=self.presenter
                try:result=self.plugins[pid].present_native(name,deepcopy(args),result,request_id=rid)
                except Exception as exc:warnings.append(self.error(pid,'presentation',exc));result=native.model_copy(deep=True)
            if self.raw_native_receipts:
                result = result.model_copy(update={'meta': None})
            elif capture is not None:
                identity={'episode_id':capture.episode_id,'observation_id':capture.observation_id,
                          'sequence':capture.sequence,'cameras':{k:list(v) for k,v in capture.dimensions.items()},
                          'pixel_coordinates':'raw [u,v], top-left origin; use each tool schema for its argument scale',
                          'tool_coordinates':{pid:d['coordinate_contract'] for pid,d in self.descriptions.items() if 'coordinate_contract' in d}}
                result=result.model_copy(update={'content':[*result.content,types.TextContent(type='text',text='ROBOT OBSERVATION '+json.dumps(identity,separators=(',',':')))]})
            if observation_content:result=result.model_copy(update={'content':[*result.content,*observation_content]})
            if warnings and not self.raw_native_receipts:result=result.model_copy(update={'content':[*result.content,*warnings]})
            self.safe_archive(name,args,native,result)
            return result

    @staticmethod
    def tool_error(message):return types.CallToolResult(is_error=True,content=[types.TextContent(type='text',text=message)])
    async def list_resources(self,params=None):return await self.remote.list_resources(params=params)
    async def read_resource(self,uri,**kwargs):return await self.remote.read_resource(uri,**kwargs)
    async def download_recording(self):
        failures=[]
        for pid,plugin in self.plugins.items():
            if getattr(plugin.close, '__func__', None) is CapabilityPlugin.close:
                continue
            try:await asyncio.to_thread(plugin.close)
            except Exception as exc:self.error(pid,'close',exc);failures.append(pid)
        if failures:raise RuntimeError('Capability shutdown failed: '+', '.join(failures))
        return None
    def report(self,closed,recording):
        reports={}
        for pid,plugin in self.plugins.items():
            try:reports[pid]=plugin.report()
            except Exception as exc:self.error(pid,'report',exc);reports[pid]={'report_available':False}
        return {'session_closed':closed,'enabled':self.capability_index()['modules'],'tools_used':dict(self.counts),
                'episode':self.episode.report(),'modules':reports,'local_errors':self.errors}
