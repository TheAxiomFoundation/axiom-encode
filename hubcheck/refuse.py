"""Does the preparation refuse the same as main? One small checkout, a target with three imports, workspace and prompt.

A link is put in before (or during, or shortly before) the k-th audit, for every k and every kind of link: once with main's two functions, once with those of the commit under test. Compared: every audit's number, outcome and words, the final refusal, else prompt and files. A third side leaves out the look at the folders, to see that this comparison finds a difference.
"""
import ast,atexit,contextlib,hashlib,io,os,pathlib,shutil,subprocess,sys,tempfile,time
T0=time.monotonic(); G=os.getcwd(); sys.dont_write_bytecode=True
M='06cdce019da11f14ac01aac7e50b3f707caa5ff6'; EV,VP='src/axiom_encode/harness/evals.py','src/axiom_encode/harness/validator_pipeline.py'
def g(d,*a): return subprocess.run(['git','-C',d,*a],capture_output=True,text=True,check=True).stdout
assert g(G,'rev-parse','HEAD').strip()==M and not g(G,'status','--porcelain')
from axiom_encode.harness import evals,validator_pipeline as V
assert pathlib.Path(evals.__file__).resolve()==pathlib.Path(G,EV).resolve()
print(sys.platform,sys.version.split()[0],flush=True)
E,P=g(G,'show',f'{M}:{EV}'),g(G,'show',f'{M}:{VP}')
def fn(s,name): n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name==name); return 'from __future__ import annotations\n'+ast.unparse(n)
PW,GD,SC,RM='prepare_eval_workspace','_format_existing_target_validation_guidance','_symlink_audit_memo_scope','_reject_rulespec_checkout_symlinks_memoized'
OK={(evals,PW):fn(E,PW),(evals,GD):fn(E,GD),(V,SC):fn(P,SC),(V,RM):fn(P,RM)}
WITH='with _symlink_audit_memo_scope():'
from collections import Counter
MAIN='030acba0d3ec446ad74348f9e5683a379d2acae2'; EM,PM=g(G,'show',f'{MAIN}:{EV}'),g(G,'show',f'{MAIN}:{VP}')
def rest(t,names):   # a file without these functions: everything else has to be the same text
    n=ast.parse(t); n.body=[x for x in n.body if not(isinstance(x,ast.FunctionDef) and x.name in names)]; return ast.unparse(n).replace(' _symlink_audit_memo_scope,','')
D=tempfile.mkdtemp(prefix='t-',dir=os.environ['RUNNER_TEMP']); atexit.register(shutil.rmtree,D,True); D=pathlib.Path(D)
ns={'__name__':'helpers'}; exec(compile(g(G,'show',f'{M}:tests/test_workspace_symlink_audit.py'),'helpers','exec'),ns)
C=ns['_checkout'](D,3); O=D/'outside'; O.mkdir(); (O/'a.yaml').write_text('format: rulespec/v1\nrules: []\n'); X=C/'us/statutes/7'; (X/'8.yaml').write_text('format: rulespec/v1\nrules: []\n'); (X/'sub').mkdir(); (X/'sub/9.yaml').write_text('format: rulespec/v1\nrules: []\n'); shutil.copytree(X/'sub',O/'sub'); P10=C/'us-ga'/ns['DIRECTORY']/'block-10.yaml'; shutil.copy(P10,O/'block-10.yaml')
def link(at,to):
    def put(): at.symlink_to(to)
    return put,at.unlink
def instead(at,to):
    def put(): at.rename(D/'aside'); at.symlink_to(to)
    def back(): at.unlink(); (D/'aside').rename(at)
    return put,back
def set_back():
    a=X/'l.yaml'
    def put(): t=X.stat(); a.symlink_to(O/'a.yaml'); os.utime(X,ns=(t.st_atime_ns,t.st_mtime_ns))
    return put,a.unlink
def nested():
    n=X/'new'/'deep'
    def put(): n.mkdir(parents=True); (n/'l').symlink_to(O/'a.yaml')
    return put,lambda: shutil.rmtree(X/'new')
K={'a link to a file outside':link(X/'l.yaml',O/'a.yaml'),'a link to a folder outside':link(X/'l',O/'sub'),'a link to a file inside':link(X/'l.yaml',X/'8.yaml'),'a link to nothing':link(X/'l.yaml',O/'none'),
 'a link in place of a file':instead(X/'8.yaml',O/'a.yaml'),'a link in place of a folder':instead(X/'sub',O/'sub'),'a link in .git':link(C/'.git/l',O/'a.yaml'),'a link, folder time set back':set_back(),
 'a link in place of an imported module':instead(P10,O/'block-10.yaml'),'a link in a new nested folder':nested(),'a link at the top':link(C/'l',O/'a.yaml')}
JOBS=[(k,'before') for k in K]+[('a link to a file outside','during the walk'),('a link in .git','during the walk'),('a link to a file outside','gone again before the audit')]
def use(side):
    E1,P1=(EM,PM) if side=='main' else (E,P)
    for m,t,f in((evals,E1,PW),(evals,E1,GD),(V,P1,SC),(V,P1,RM)):
        c=fn(t,f)
        if side=='broken' and f==RM: assert c.count('if current_stamps == memoized.directory_stamps:')==1; c=c.replace('if current_stamps == memoized.directory_stamps:','if True:')
        exec(compile(c,f'<{f}>','exec'),m.__dict__)
    evals._symlink_audit_memo_scope=V._symlink_audit_memo_scope
real,ow=V._reject_rulespec_checkout_symlinks,os.walk; st={}
def audit(c,*,label):
    st['n']+=1; n=st['n']; mine=n==st['k']; put,back=st['kind']
    if mine and st['when']=='before': put(); st['in']=True
    if mine and st['when'].startswith('gone'): put(); back()
    if mine and st['when'].startswith('during'): st['mid']=True
    try: real(c,label=label); st['log'].append((n,label,'passed'))
    except Exception as e: st['log'].append((n,label,type(e).__name__,str(e))); raise
    finally:
        if st.pop('mid',False): put(); st['in']=True
def walk(top,*a,**k):
    for cur,ds,fs in ow(top,*a,**k):
        yield cur,ds,fs
        if st.get('mid') and pathlib.Path(cur)==(X if 'outside' in st['name'] else C/'.git'): st.pop('mid'); st['kind'][0](); st['in']=True
V._reject_rulespec_checkout_symlinks=audit; V.os.walk=walk
def run(side,name,when,k):
    use(side); V._SYMLINK_AUDIT_MEMO.set(None); st.clear(); st.update(n=0,k=k,kind=K[name],name=name,when=when,log=[]); out=D/'out'
    try:
        w=ns['_workspace'](C,out); p=ns['_prompt'](w); h=hashlib.sha256(p.encode())
        for f in sorted(out.rglob('*')):
            if f.is_file(): h.update(str(f.relative_to(out)).encode()+b'\0'+f.read_bytes())
        end=('done',h.hexdigest())
    except Exception as e: end=(type(e).__name__,str(e))
    finally:
        if st.get('in'): st['kind'][1]()
        shutil.rmtree(out,True)
    return st['log'],end
same=[rest(E,(PW,GD))==rest(EM,(PW,GD)),rest(P,(SC,))==rest(PM,(SC,))]; print('all other functions are the same text as on main:',same,f'{time.monotonic()-T0:.0f} s',flush=True)
b=run('main','a link to a file outside','never',0); assert b==run('new','a link to a file outside','never',0) and b[1][0]=='done',b; N=len(b[0]); print(f'{N} audits in one preparation, equal without a link, {time.monotonic()-T0:.0f} s',flush=True)
tot=Counter(); bad=0
for name,when in JOBS:
    r=Counter()
    for k in range(1,N+1):
        m,n=run('main',name,when,k),run('new',name,when,k); r['equal' if m==n else 'DIFFERENT']+=1; r['refused by main' if any(len(x)==4 for x in m[0]) else 'not refused by main']+=1
        if m!=n: print('DIFFERENT',name,when,k,m,n,flush=True)
        if name=='a link to a file outside' and when=='before' and run('broken',name,when,k)!=m: bad+=1
    tot+=r; print(f'{name}, {when}: {dict(r)} {time.monotonic()-T0:.0f} s',flush=True)
assert run('main','a link to a file outside','never',0)==b; print(f'together: {dict(tot)}; without the look at the folders {bad} of {N} differ from main',flush=True); sys.exit(not(all(same) and not tot['DIFFERENT'] and bad))
