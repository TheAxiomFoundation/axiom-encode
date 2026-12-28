"""profile_prepare.py <unit>: workspace and prompt of one unit of title 26 with an invented text, up to the model call, looked at every 10 ms. Keeps stacks with wall and processor seconds, and counts inputs that come more than once."""
import time; T0=time.monotonic()
import sys,os,subprocess,json,hashlib,pathlib,shutil,threading
from collections import Counter,defaultdict
H=os.environ['RUNNER_TEMP']; T=os.getcwd(); M=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip(); UNIT=sys.argv[1]
P=subprocess.Popen
class Guard(P):
    def __init__(s,a,*r,**k):
        if any(x in os.path.basename(str((a if isinstance(a,(list,tuple)) else [a])[0])) for x in('codex','claude')): raise SystemExit('REFUSED a model program')
        super().__init__(a,*r,**k)
subprocess.Popen=Guard
from axiom_encode.harness import evals; import yaml
load_s=time.monotonic()-T0
def mine(f):   # the encoder functions on this stack, outermost first
    o=[]
    while f is not None:
        c=f.f_code
        if T+'/src/axiom_encode/' in c.co_filename: o.append(c.co_filename.split('/src/axiom_encode/')[1].removesuffix('.py').replace('harness/','')+':'+c.co_qualname)
        f=f.f_back
    return tuple(reversed(o))
seen={k:defaultdict(Counter) for k in('yaml python','yaml C','read','git','walk')}; size=Counter()
def note(kind,key,n=1):
    s=mine(sys._getframe(2)); seen[kind][key][s[-1] if s else '?']+=1; size[kind,key]=n
def wrap(cls,name,kind,key):
    f=getattr(cls,name)
    def w(self,*a,**k): note(kind,*key(self,*a)); return f(self,*a,**k)
    setattr(cls,name,w)
tx=lambda self,s=b'',*a: (hashlib.sha1(s if isinstance(s,bytes) else str(s).encode()).hexdigest()[:16],len(s) if isinstance(s,(str,bytes)) else 0)
wrap(yaml.SafeLoader,'__init__','yaml python',tx)
if hasattr(yaml,'CSafeLoader'): wrap(yaml.CSafeLoader,'__init__','yaml C',tx)
for n in('read_text','read_bytes'): wrap(pathlib.Path,n,'read',lambda self,*a: (str(self),1))
_run=subprocess.run
def run(a,*r,**k):
    if str(a[0]).endswith('git'): note('git',' '.join(map(str,a))+' @'+str(k.get('cwd') or ''))
    return _run(a,*r,**k)
subprocess.run=run
_w=os.walk
def walk(top,*a,**k): note('walk',str(top)); return _w(top,*a,**k)
os.walk=walk
from axiom_encode import scan_memo as SM
last=['']; per=defaultdict(lambda:[0,0.0,0]); _rt=pathlib.Path.read_text
def read_text(self,*a,**k): last[0]=str(self); return _rt(self,*a,**k)
pathlib.Path.read_text=read_text; _sl=SM._safe_load_with_node
def safe(content):
    c=time.thread_time()
    try: return _sl(content)
    finally: x=per[last[0]]; x[0]+=1; x[1]+=time.thread_time()-c; x[2]=len(content)
SM._safe_load_with_node=safe
main=threading.main_thread().ident; wall,cpu=Counter(),Counter(); stop=threading.Event(); marks={}
def kids(): x=os.times(); return x.children_user+x.children_system
def look():
    w0,c0,k0=time.monotonic(),time.process_time(),kids()
    while not stop.wait(0.01):
        s=mine(sys._current_frames().get(main)); w,c,k=time.monotonic(),time.process_time(),kids(); wall[s]+=w-w0; cpu[s]+=c-c0+k-k0; w0,c0,k0=w,c,k
def save(done):
    top={k:sorted(((sum(c.values()),size[k,key],key,dict(c.most_common(4))) for key,c in d.items()),key=lambda x:(-x[0],-x[1]))[:60] for k,d in seen.items()}
    tot={k:dict(calls=sum(sum(c.values()) for c in d.values()),different=len(d),chars_all=sum(sum(c.values())*size[k,key] for key,c in d.items()),chars_different=sum(size[k,key] for key in d),by_caller=dict(sum((c for c in d.values()),Counter()).most_common(14))) for k,d in seen.items()}
    json.dump(dict(unit=UNIT,commit=M[:9],done=done,marks=marks,load=os.getloadavg(),parses=sorted(([p.removeprefix(str(R)+'/'),*v] for p,v in per.items()),key=lambda x:-x[2]),totals=tot,repeated=top,stacks=[(round(v,3),round(cpu[s],3),s) for s,v in wall.most_common()]),open(f'{H}/{UNIT}.json','w'))
D=None; R=pathlib.Path(os.environ['RULES']); J=R/'us'; U=(f'us/statute/26/{UNIT}',f'statutes/26/{UNIT}.yaml'); text=('A household reports substantial winnings. '*2000)[:{'119':5500,'30D':18600}[UNIT]]
hd=lambda: _run(['git','-C',str(R),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
RH=hd(); out=pathlib.Path(H)/f'work-{UNIT}-{os.getpid()}'; l0=os.getloadavg()[0]; th=threading.Thread(target=look,daemon=True); th.start(); t=time.monotonic(); c0=time.process_time()+kids()
ws=evals.prepare_eval_workspace(citation=U[0],runner=evals.parse_runner_spec('codex:gpt-6.2-sol'),output_root=out,source_text=text,axiom_rules_path=J,mode='repo-augmented',extra_context_paths=[],target_relative_output=pathlib.Path(U[1])); marks['workspace']=[round(time.monotonic()-t,1),round(time.process_time()+kids()-c0,1)]
pr=evals._build_eval_prompt(U[0],'repo-augmented',ws,ws.context_files,target_file_name=pathlib.Path(U[1]).name,target_ref_prefix=U[0].split('/')[0]+':'+U[1].removesuffix('.yaml'),include_tests=True,runner_backend='codex',require_complete_source_unit=True); marks['with prompt']=[round(time.monotonic()-t,1),round(time.process_time()+kids()-c0,1)]
stop.set(); th.join(); marks.update(import_s=round(load_s,1),rules=RH[:9],load_start=round(l0),prompt=hashlib.sha256(pr.encode()).hexdigest()[:16]); shutil.rmtree(out); save(True)
assert hd()==RH if D is None else True,'the rule folder moved'; print(json.dumps(marks))
