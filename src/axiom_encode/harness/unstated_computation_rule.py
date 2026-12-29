"""RULE, version 2. When does a finding of formula-branch-unwitnessed stay?

A clause is the text that the check names. A rule QUOTES the clause if one of its proof excerpts lies in the clause,
holds the clause, or shares six words in a row with it.

The finding STAYS if one of these is true:
  T   the clause states an operation in one of the closed forms below (words or a printed sign);
  M1  a derived rule that quotes the clause does arithmetic (+ - * / round min max sum);
  M2  a derived number rule that quotes the clause only copies one input.
Else it is released: the text states no operation, and the module claims none for it.
Anything that can't be read (no rule list, no case list) stays. The tests play no part: a stated operation always stays.
"""
import re,sys,collections
from .unstated_computation_forms import mask
A=r'\$\s?\d[\d,]*(?:\.\d+)?'
N=r'(?:\d+(?:\.\d+)?\s*(?:%|per\s?cent)|(?:\w+[- ])?\w+\s+per\s?cent)'
WORDS=[
 ('-',r'\bminus\b|(?<!or )(?<!or\n)\bless\b(?!(?:\s+[A-Za-z-]+){1,3}\s+than\b|\s+than\b)|\bsubtract\w*|\bdeduct(?:s|ed|ing)?\b|\breduced\s+by\b|\bdifference\s+between\b|\bin\s+excess\s+of\b|\bexceeds?\s+(?:one[- ])?half\b|\bmore\s+than\s+half\s+of\b|\bdisregard\s+of\b|\b(?:first|next)\s+'+A+r'[^.;]{0,200}\b(?:disregarded|excluded|deducted|exempt|not\s+counted)\b|\b(?:disregard|exclude|deduct)\s+the\s+first\s+'+A),
 ('+',r'\bplus\b|\bPlus\b|\bsum\s+of\b|\badd(?:s|ed|ing)?\b[^.;]{0,120}\b(?:to|and|together)\b|\btotal\s+of\b|\bcombined\s+(?:total|amount)\b'),
 ('*',N+r'\s+of\b|\d\s*%\s*of\b|\bpercentage\s+of\b|\bmultipl\w+\b|\b\d+(?:\.\d+)?\s+times\b|\btimes\s+(?:the\s+)?(?:\d|number\b)|\bwage\s+times\b|\btwice\s+(?:the|its|that)\b|\b(?:one[- ])?(?:half|third|fourth|quarter)\s+of\b|\btwo[- ]thirds\s+of\b|\b\d/\d+\s+(?:of\b|\w+)'),
 ('/',r'\bdivid(?:e|es|ed|ing)\b[^.;]{0,200}\b(?:by|between|among|over|evenly|equally)\b|\bpro[- ]?rat\w+|\baverag(?:e|ed|ing)\s+(?:over|by|the)\b|\baverage\s+of\b'),
 ('round',r'\bround(?:s|ed|ing)?\b[^.;]{0,80}\b(?:up|down|to|nearest|next)\b'),
 ('max',r'\bwhichever\s+is\s+(?:the\s+)?(?:more|greater|greatest|higher|highest|larger|less|lesser|least|lower|lowest|smaller)\b|\b(?:greater|greatest|higher|highest|larger|lesser|least|lower|lowest|smaller)\s+(?:of|amount\s+is)\b'),
 ('order',r'\b(?:determined|computed|calculated|applied|deducted|subtracted)\s+(?:before|after)\s+(?:the\s+)?(?:computation|calculation|determination|deduction)\b'),
]
LABEL=r'(?:Line|Column|Step|Row|Box|Item)'
def signs(m):
    """operations by a printed sign, on the text after the closed no-operator forms"""
    s=set()
    if re.search(r'[×÷]',m): s|={'*' if c=='×' else '/' for c in re.findall(r'[×÷]',m)}
    eq=bool(re.search(r'[\w)%][ \t]*=[ \t]*[\w($]',m))
    for x in re.finditer(r'(?P<l>[\w$.,%)’\']+)(?P<a>\s*)(?P<o>[+*/•·−–-])(?=(?P<b>\s*)(?P<r>[\w$(.,’\']+))',m):
        o={'−':'-','–':'-','•':'*','·':'*'}.get(x['o'],x['o']); l,r=x['l'].strip('.,;:)'),x['r'].strip('.,;:(')
        if not l or not r: s.add(o); continue
        if o=='-' and not (x['a'] and x['b']) : continue                      # a hyphen inside a word, a code or a number
        amount=bool(re.search(r'[$%]',l+r)) or bool(re.fullmatch(r'\d+\.\d+',l) or re.fullmatch(r'\d+\.\d+',r))
        lower=l[-1:].isalpha() and r[0].isalpha() and l[0].islower() and r[0].islower()
        lab=bool(re.search(LABEL+r'\s+\w+\s*$',m[:x.end('l')]) and (o=='-' or o=='+' or o=='/'))
        if o=='+' or eq or amount or lab: s.add(o)
        elif o=='-' and l[-1].isalpha() and l[0].islower() and r[0].isupper(): s.add('-')      # benefits - Unemployment: no title, so strict
        elif lower and (o in '-*' or x['a']): s.add(o)                          # gross income - deductions, income / size
        elif o=='/' and re.search(r'[$%]',m) and l[-1:].isalpha() and r[0].isalpha(): s.add('-')  # child/spousal beside an amount: strict
        elif o=='-' and l.isdigit() and r.isdigit() and len(l)<4: s.add('-')                        # 500 - 200 (a rising pair is a range)
        elif o=='/' and re.fullmatch(r'(?:hour|day|week|month|year|person|member|people|size|household)s?',r,re.I) or o=='/' and re.fullmatch(r'hours?',l,re.I): s.add('/')
        elif o in '*/' and (l.isdigit()!=r.isdigit()) and not re.fullmatch(r'\d{4,}',l): s.add(o)     # income/12, 40 * hours
        elif o=='-' and l[0].isupper() and r[0].isupper() and len(m.split())<12: s.add('-')          # Countable Income - Exemptions
        elif o=='*' and (len(l)==1 or len(r)==1): s.add('*')
    return s
def text_ops(t):
    m=mask(' '.join(t.split()))[0]; m2=re.sub(r'\bPLUS\b','x',m) if re.search(r'\b[a-z]{3,}\b',m) else m
    return {o for o,p in WORDS if re.search(p,m2,0 if o=='+' else re.I) or (o=='+' and re.search(r'\bPLUS\b',m2))}|signs(m2)
norm=lambda s:re.sub(r'\W+',' ',s.lower()).strip()
def quotes(r,t):
    n=norm(t)
    for a in (((r.get('metadata') or {}).get('proof') or {}).get('atoms') or []):
        e=norm((a.get('source') or {}).get('excerpt') or '')
        if not e: continue
        if f' {e} ' in f' {n} ' or f' {n} ' in f' {e} ': return True
        w=e.split()
        if any(f' {" ".join(w[i:i+6])} ' in f' {n} ' for i in range(len(w)-5)): return True
    return False
def fops(f):
    s=set(); f=re.sub(r'"[^"]*"|\'[^\']*\'','x',f)                            # no sign inside a quoted text
    if re.search(r'(?<=[\w)])\s*-\s*(?=[\w(])',f): s.add('-')
    if '+' in f or re.search(r'\bsum\w*\(',f): s.add('+')
    if '*' in f: s.add('*')
    if '/' in f: s.add('/')
    if re.search(r'\b(?:floor|ceil|round)\w*\(',f): s.add('round')
    if re.search(r'\b(?:min|max)\(',f): s.add('max')
    return s
def judge(t,rules,cases):
    if not isinstance(rules,list) or not isinstance(cases,list): return 'stays','unread',set()
    fm={r['name']:' '.join(str(v.get('formula')) for v in r.get('versions') or []) for r in rules if r.get('kind')=='derived'}
    par={}
    for r in rules:
        if r.get('kind')=='parameter':
            try: par[r['name']]=round(float(str(r['versions'][-1].get('formula')).strip()),6)
            except Exception: pass
    ops=text_ops(t)
    if ops: return 'stays','T '+' '.join(sorted(ops)),ops
    for r in rules:
        if r['name'] not in fm or not quotes(r,t): continue
        f=fm[r['name']]
        if fops(f): return 'stays','M1 '+r['name'],ops
        if r.get('dtype') not in ('Judgment','Boolean','String','Text') and re.fullmatch(r'\s*[A-Za-z_]\w*\s*',f) and f.strip() not in fm and f.strip() not in par and f.strip() not in ('true','false'): return 'stays','M2 '+r['name'],ops
    return 'released','',ops
