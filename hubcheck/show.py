"""show.py <file.json> ...: where the time goes, by the encoder's functions."""
import json,sys
from collections import Counter
def table(name,rows,n):
    print(f'-- {name}')
    for k,(w,c) in sorted(rows.items(),key=lambda x:-x[1][0])[:n]: print(f'{w:8.1f} s wall {c:8.1f} s processor  {k}')
for f in sys.argv[1:]:
    d=json.load(open(f)); W=sum(x[0] for x in d['stacks']); C=sum(x[1] for x in d['stacks']); print(f"=== {d['unit']} {d['commit']} {d['marks']} sampled {W:.1f} s wall, {C:.1f} s processor")
    lvl={2:{},3:{},4:{}}; inc,leaf={},{}
    for w,c,s in d['stacks']:
        for n in lvl:
            k=' > '.join(s[:n]); a=lvl[n].setdefault(k,[0,0]); a[0]+=w; a[1]+=c
        for k in set(s): a=inc.setdefault(k,[0,0]); a[0]+=w; a[1]+=c
        a=leaf.setdefault(s[-1] if s else '?',[0,0]); a[0]+=w; a[1]+=c
    table('first two levels',lvl[2],14); table('first three levels',lvl[3],22); table('a function with all it calls',inc,45); table('a function alone',leaf,25)
    for k,v in d['totals'].items(): print(k,{a:b for a,b in v.items()})
    for k,v in d['repeated'].items():
        print('repeated',k); [print('   ',x[0],'times',x[1],'characters',str(x[2])[-150:],x[3]) for x in v[:8] if x[0]>1]
    p=d['parses']; g=Counter(); m=Counter(); b=Counter()
    for path,n,sec,ch in p: t='tariff files' if '/us-tariff-' in path else 'all others'; g[t]+=sec; m[t]+=1; b[t]+=ch
    for t in g: print(f'pure-Python parses of the scan: {t}: {m[t]} files, {b[t]/1e6:.1f} MB, {g[t]:.1f} s')
    for x in p[:12]: print('   ',x[0],x[1],'times',round(x[2],2),'s',x[3],'characters')
