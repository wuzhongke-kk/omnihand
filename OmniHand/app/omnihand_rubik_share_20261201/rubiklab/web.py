"""Local control panel for the same packaged planner and physical solver."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from urllib.request import urlopen
from threading import Lock, Thread

from .cli import load_solver, normalize, plan, submit_solve
from .progress import RUN_ID, describe, load_record

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>魔方求解工作台</title>
<style>
*{box-sizing:border-box}body{max-width:860px;margin:45px auto;padding:0 20px;background:#101923;color:#ecf5fd;font:16px system-ui}
form{display:flex;gap:8px;flex-wrap:wrap}input,button{padding:11px;border:1px solid #63819c;color:inherit;background:#1d3044;border-radius:7px;font:inherit}
input{min-width:12em;flex:1}button{cursor:pointer}button:disabled{opacity:.55;cursor:wait}
section,pre,details{background:#1a2838;border-radius:10px;padding:18px;margin:16px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0 0;padding:0}
h1{margin-bottom:16px}h2{font-size:1.2rem;margin:0 0 10px}p{margin:8px 0}.muted{color:#b4c8da;font-size:.9rem}
progress{width:100%;height:16px;accent-color:#68d8c4}ol{display:flex;flex-wrap:wrap;gap:7px;padding:0;list-style:none}
li{padding:5px 9px;border-radius:6px;color:#b4c8da;background:#263849}li[data-state="done"]{color:#9ef0d5;background:#164139}
li[data-state="now"]{color:#fff1bc;background:#514223}li[data-state="failed"]{color:#ffd4d4;background:#532d33}a{color:#8ee2ff}summary{cursor:pointer}
</style>
<h1>魔方求解工作台</h1>
<form><input name="scramble" aria-label="打乱序列" placeholder="例如 B U" required>
<button value="plan">只规划</button><button value="solve">物理求解</button></form>
<section hidden id="panel">
<h2 id="headline" role="status">等待开始</h2>
<p id="message"></p><progress id="bar" aria-label="已验收技能进度" hidden></progress>
<ol id="skills" aria-label="技能列表"></ol><p class="muted" id="meta"></p>
<p id="download"></p>
<section id="trial-panel" hidden>
<h3>隔离试跑进度</h3><p id="trial-status"></p>
<progress id="trial-bar" aria-label="隔离分支已验收技能进度" hidden></progress>
<p class="muted" id="trial-note"></p>
</section></section>
<details id="detail" hidden><summary>原始记录</summary><pre id="raw"></pre></details>
<script>
const $=s=>document.querySelector(s), form=$('form');
const labels={preparing:'正在检查运行环境',queued:'已排队',planning:'正在规划技能路线',simulating:'正在执行物理求解',
 exploring:'已保存现场，正在隔离试跑',verified_replay:'方案已通过，正在从保存点正式续跑',
 rendering:'物理求解已完成，正在生成视频',dual_render:'正在渲染双视角视频',complete:'求解完成',
 already_solved:'魔方已还原，无需执行',no_plan:'当前技能库未找到可执行路线',failed:'求解未完成',interrupted:'电脑重启，求解已中断',idle:'等待开始'};
let timer, request=0;
function show(data, planning=false){
 const p=data.progress||{}, live=data.running===true;
 const phase=p.phase||'idle', heading=labels[phase]||((live?'求解进行中':'求解结束')+'（'+phase+'）');
 $('#panel').hidden=false;$('#detail').hidden=false;$('#raw').textContent=JSON.stringify(data,null,2);
 const n=p.total||0, done=p.completed||0, i=p.current;
 if(data.watch_label)document.title=data.watch_label+' · 魔方求解';
 $('#headline').textContent=planning?(data.error?'规划未完成':(data.skills?'规划完成':'未找到规划路线')):heading;
 let failure=p.failure||data.error;
 if(failure && typeof failure==='object') failure=failure.error||JSON.stringify(failure);
 $('#message').textContent=failure||(!planning&&n?'已验收 '+done+' / '+n+' 个技能'+(i!=null?' · 正在执行第 '+(i+1)+' 个':''):'');
 if(data.watch_only&&!data.run)$('#message').textContent='等待 '+(data.watch_label||'这个版本')+' 的运行记录，启动后会自动显示。';
 const bar=$('#bar');bar.hidden=!n||planning;if(n){bar.max=n;bar.value=Math.min(n,done)}
 const list=$('#skills');list.replaceChildren();
 (planning?data.skills||[]:p.skills||[]).forEach((skill,k)=>{
   const li=document.createElement('li'), op=p.operations?.[k];
   li.textContent=(k+1)+'. '+skill+(op?' · '+op:'');
   if(!planning){li.dataset.state=k<done?'done':k===i?'now':!live&&failure&&k===done?'failed':'remaining';}
   if(k===i)li.setAttribute('aria-current','step');list.append(li);
 });
 const meta=[];
 if(p.elapsed_s!=null)meta.push('已用 '+Math.floor(p.elapsed_s/60)+' 分 '+p.elapsed_s%60+' 秒');
 if(p.steps!=null)meta.push('最近验收时累计 '+p.steps.toLocaleString()+' 仿真步');
 const b=p.branches, tp=b?.trial_progress;
 const trialPanel=$('#trial-panel'), trialBar=$('#trial-bar');
 trialPanel.hidden=!b?.status||planning;
 trialBar.hidden=!tp?.total;
 if(tp?.total){trialBar.max=tp.total;trialBar.value=Math.min(tp.total,tp.completed||0);}
 if(b?.status){
   const labels={original:'原路线',alternate:'备用路线',pregrasp:'主动换抓'};
   const current=b.candidate_running;
   let detail=current?'第 '+b.trial_index+' 条：'+(labels[current]||current)
       :b.selected?'选中：'+(labels[b.selected]||b.selected):'已结束';
   if(tp?.total)detail+=' · 已验收 '+tp.completed+' / '+tp.total+' 个技能';
   else if(current)detail+=' · 等待该分支首个验收点';
   $('#trial-status').textContent=detail;
   const note=[];
   if(tp?.since_checkpoint_steps!=null)note.push('从分叉点推进 '+(tp.since_checkpoint_steps/1000).toFixed(2)+' 仿真秒');
   if(tp?.replans)note.push('分支已重规划 '+tp.replans+' 次');
   note.push('已试完 '+(b.candidates?.length||0)+' 条；不计入上方正式轨迹');
   $('#trial-note').textContent=note.join(' · ');
 }

 if(b?.status){
   const names={original:'原 V2',alternate:'改走备用路线',pregrasp:'主动换抓'};
   const name=k=>names[k]||k;
   if(b.checkpoint_steps!=null)meta.push('分叉点 '+(b.checkpoint_steps/1000).toFixed(2)+' 仿真秒');
   if(b.candidate_running)meta.push('正在试跑：'+name(b.candidate_running));
   for(const row of b.candidates||[])meta.push(name(row.name)+'：'+(row.solved?(row.physics_steps/1000).toFixed(2)+' 仿真秒并通过终检':'未通过'));
   if(b.selected)meta.push('选中：'+name(b.selected));
 }
 if(p.replans)meta.push('重规划 '+p.replans+' 次');
 if(live&&phase==='simulating')meta.push('单个技能内不估算百分比');
 $('#meta').textContent=meta.join(' · ');
 const box=$('#download');box.replaceChildren();
 if(data.video_url){const a=document.createElement('a');a.href=data.video_url;a.textContent='观看 / 下载仿真视频';box.append(a);}
 form.querySelectorAll('button').forEach(b=>b.disabled=live||data.watch_only);
}
async function poll(id, initial=false){
 try {
   const r=await fetch('/status',{cache:'no-store'}), data=await r.json();
   if(id!==request)return;
   if(!initial||data.running||data.watch_only||data.progress?.phase!=='idle')show(data);
   if(data.running||data.watch_only)timer=setTimeout(()=>poll(id),data.running?1200:2500);
 } catch(error){
   if(id!==request)return;
   $('#panel').hidden=false;$('#headline').textContent='暂时读不到进度，正在重连';
   timer=setTimeout(()=>poll(id),2500);
 }
}
form.addEventListener('submit',async e=>{
 e.preventDefault();const id=++request;clearTimeout(timer);
 $('#panel').hidden=false;$('#headline').textContent='正在提交…';$('#message').textContent='';
 form.querySelectorAll('button').forEach(b=>b.disabled=true);
 const action=e.submitter?.value||'plan';
 try {
   const r=await fetch('/'+action,{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({scramble:form.scramble.value})});
   const data=await r.json();if(id!==request)return;
   if(r.status===202||r.status===409){await poll(id);return;}
   show(data,action==='plan');
 } catch(error){if(id===request)show({error:String(error)});}
});
poll(request,true);
</script></html>"""

def serve(context):
    state = {"running":False}
    mutex = Lock()
    watch_setting = os.environ.get("RUBIKLAB_WATCH_RUN", "")
    watch_label = os.environ.get("RUBIKLAB_WATCH_LABEL", "")
    try:
        with open('/proc/stat') as proc:
            boot_time = int(next(line.split()[1] for line in proc if line.startswith('btime ')))
    except (OSError, StopIteration, ValueError):
        boot_time = 0

    if watch_setting and watch_setting != "latest" and not RUN_ID.fullmatch(watch_setting):
        raise ValueError("Invalid watch run ID")

    def snapshot():
        with mutex:
            value = dict(state)
        watch = watch_setting
        if watch_setting == "latest":
            runs = [path.parent.name for path in context.runs.glob('signed_solve_*/job.json')]
            watch = max(runs, default="")
        if watch and not value.get("run") and not value.get("running") and not value.get("result"):
            job = load_record(context.runs / watch / "job.json")
            phase = job.get("phase")
            running = phase in ("queued", "simulating", "rendering")
            if running and (context.runs / watch / "job.json").stat().st_mtime < boot_time:
                running = False
                phase = "interrupted"
            old = {}
            try:
                if watch_setting == 'latest': raise OSError('dedicated output watcher')
                with urlopen("http://127.0.0.1:8780/status", timeout=0.7) as response:
                    old = json.load(response)
            except (OSError, ValueError):
                pass
            old_result = old.get("result") or {}
            if old.get("running") and old.get("scramble")==job.get("scramble"):
                running = True
            elif old_result.get("run")==watch:
                phase = old_result.get("phase", phase)
                running = False
            value = dict(running=running,run=watch,scramble=job.get("scramble"),
                         result={} if running else (old_result if old_result.get("run")==watch else {"phase":phase}))
            if running and phase=="complete":
                value["stage"]="dual_render"
            if not running and phase=="complete" and any((context.runs / watch / f).is_file() for f in ("dual_view.mp4","accelerated_1x.mp4")):
                value["video_url"]="/video"

        if watch_setting:
            value.update(watch_only=True,watch_label=watch_label)
        value["progress"] = describe(context.runs, value)
        return value

    def run_trial(scramble):
        try:
            def report(**fields):
                with mutex:
                    state.update(fields)
            result = submit_solve(context,scramble,progress=report)
            value = {"running":False,"result":result,"run":result.get("run"),"scramble":scramble}
            if result["phase"]=="complete":
                value["video_url"]="/video"
            with mutex:
                state.clear()
                state.update(value)
        except Exception as exc:
            with mutex:
                state.update(running=False,error=str(exc))
                state.pop("stage", None)

    class Web(BaseHTTPRequestHandler):
        def answer(self, code, body, kind="application/json; charset=utf-8"):
            raw=(body if isinstance(body,str) else json.dumps(body,ensure_ascii=False)).encode()
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path=="/":
                return self.answer(200,PAGE,"text/html; charset=utf-8")
            if self.path=="/status":
                return self.answer(200,snapshot())
            if self.path=="/video":
                value = snapshot()
                result = value.get("result") or {}
                if value.get("video_url") and not value.get("running") and result.get("phase")=="complete":
                    root,_=load_solver(context).run_paths(value["run"])
                    path=root/"dual_view.mp4"
                    if not path.is_file():
                        path=root/"accelerated_1x.mp4"
                    if path.is_file():
                        self.send_response(200)
                        self.send_header("Content-Type","video/mp4")
                        self.send_header("Content-Length",str(path.stat().st_size))
                        self.end_headers()
                        with path.open("rb") as stream:
                            while block:=stream.read(1024*1024):
                                self.wfile.write(block)
                        return
            return self.answer(404,{"error":"missing"})

        def do_POST(self):
            try:
                if self.path not in ("/plan","/solve"):
                    return self.answer(404,{"error":"missing"})
                length = int(self.headers.get("Content-Length","0"))
                if not 1<=length<=4096 or self.headers.get_content_type()!="application/json":
                    return self.answer(400,{"error":"Expected small JSON input"})
                scramble = normalize(json.loads(self.rfile.read(length))["scramble"])
                if self.path=="/plan":
                    return self.answer(200,plan(context,scramble))
                if watch_setting:
                    return self.answer(409,{"error":"This instance is monitoring the previous run. Use the normal service to start new solves."})
                with mutex:
                    if state["running"]:
                        return self.answer(409,{"error":"A physical solve is already running"})
                    state.clear()
                    state.update(running=True,scramble=scramble)
                Thread(target=run_trial,args=(scramble,)).start()
                return self.answer(202,{"running":True,"scramble":scramble})
            except (ValueError, RuntimeError, KeyError, AttributeError) as exc:
                return self.answer(400,{"error":str(exc)})
    if watch_setting and context.port==8780:
        raise ValueError("Watch mode needs a port other than 8780")
    server=ThreadingHTTPServer(("127.0.0.1",context.port),Web)
    print(f"http://127.0.0.1:{server.server_port}",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
