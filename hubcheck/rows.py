"""The new tests as they are, then with one condition undone each time. Run in a clean checkout of the commit under test."""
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
def r(key,a,b): s=OK[key]; assert s.count(a)==1,(s.count(a),a); return {key:s.replace(a,b)}
def inside():
    s=OK[evals,PW]; a=s.index('        expanded_context, excluded_imports = _context_import_exclusions('); b=s.index('        if required_paths:\n',a); return {(evals,PW):s[:a]+'            '+s[a:b].strip().replace('\n','\n    ')+'\n'+s[b:]}
R_=[('nothing undone',{}),
 ('no memory for the workspace',r((evals,PW),WITH,'with contextlib.nullcontext():')),
 ('no memory for the prompt',r((evals,GD),WITH,'with contextlib.nullcontext():')),
 ('import exclusions inside the memory',inside()),
 ('a passed walk counts although a folder changed',r((V,RM),'if current_stamps == memoized.directory_stamps:','if True:')),
 ('memory not closed at the end',r((V,SC),'_SYMLINK_AUDIT_MEMO.reset(token)','pass')),
 ('switch ignored',r((V,SC),' or not scan_cache_enabled()',''))]
D=tempfile.mkdtemp(prefix='t-',dir=os.environ['RUNNER_TEMP']); atexit.register(shutil.rmtree,D,True); os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'; os.mkdir(D+'/tests'); N='test_workspace_symlink_audit.py'; open(f'{D}/tests/{N}','w').write(g(G,'show',f'{M}:tests/{N}'))
import pytest
class R:
    def __init__(s): s.bad=[]; s.n=0
    def pytest_runtest_logreport(s,report):
        if report.when=='call' or report.failed: s.n+=report.passed; s.bad+=[report.nodeid.split('::')[1]] if report.failed else []
for name,ch in R_:
    for (m,f),src in {**OK,**ch}.items():
        ns=m.__dict__; exec(compile(src,f'<{f}>','exec'),ns)
    evals._symlink_audit_memo_scope=V._symlink_audit_memo_scope; V._SYMLINK_AUDIT_MEMO.set(None); evals.contextlib=contextlib; x=R(); o=io.StringIO()
    with contextlib.redirect_stdout(o): pytest.main(['-q','-p','no:cacheprovider','--noconftest','-c','/dev/null','--rootdir',D,'--basetemp',D+'/b',D+'/tests/'+N],plugins=[x])
    print(f'{name:48} {x.n} passed, {len(x.bad)} failed',x.bad,f'{time.monotonic()-T0:.0f} s',flush=True)
    if bool(x.bad)==(name=='nothing undone') or not x.n: print(o.getvalue()[-3000:]); sys.exit(1)
