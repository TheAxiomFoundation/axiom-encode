"""Closed printed forms in which a sign or a word of arithmetic is no operator. Everything else stays a computation.
Built on the 273 units that are NOT in the reader sample. Scratch model for a proposal, no validator change. argv: SRC"""
import re,sys
W=r'[A-Za-z][A-Za-z’\']*'
EQ=re.compile(r'[=×÷≤≥<>]')                       # a clause with one of these signs keeps every sign
MONEY=re.compile(r'[$%]|\bper\s?cent\b',re.I)
def num(s): return float(s.replace(',','').lstrip('$'))
F=[]
def form(n):
    def d(f): F.append((n,f)); return f
    return d
@form('bullet')      # list mark: • or · before a word of two letters or more, or before the article A and a small-letter word; not after one lone letter or a bare number
def bullet(t):
    for m in re.finditer(r'[•·][ \t]*(?=(?:A[ \t]+(?:(?!per\s?cent)[a-z]{2,}|SSA\b|\d+-[a-z]+)|[A-Za-z]{2,}))',t):
        l=re.search(r'(\S+)\s*$',t[:m.start()]); l=l[1] if l else ''
        if not l or re.search(r'[A-Za-z]{2,}$|[.,:;)]$',l) or re.fullmatch(r'\S*\d-\d\S*|\S*[A-Za-z]-\d+',l): yield m.start()
@form('word/word')   # joined words, only in a clause that prints no amount and no percentage
def wslash(t):
    if MONEY.search(t): return
    for m in re.finditer(r'(?<=[A-Za-z])(?<!hours)(?<!hour)/(?=[A-Za-z])(?!(?:hour|day|week|month|year|person|member|people|size|household)s?\b)',t,re.I): yield m.start()
@form('date')        # 01/01/03, 06/13/2011, 3/2022
def date(t):
    for m in re.finditer(r'(?<![\d/$.])(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:\d{4}|\d\d)|(?:0?[1-9]|1[0-2])/(?:19|20)\d\d)(?![\d/])',t):
        yield from (m.start()+i for i,c in enumerate(m[0]) if c=='/')
@form('code/code')   # TA 05/TAR 14, HFS 1442/1442CF
def code(t):
    for m in re.finditer(r'\b[A-Z]{2,}[ ]?\d+[A-Z]*(/)(?:[A-Z]{2,}[ ]?[A-Z]?\d+[A-Z]*|\d+[A-Z]+)\b',t): yield m.start(1)
@form('rate per unit of time')  # $1,000/month: a printed amount of money and one unit
def rate(t):
    for m in re.finditer(r'\$[\d,]+(?:\.\d\d)?(/)(?:hour|hr|day|week|wk|month|mo|year|yr|person)\b',t): yield m.start(1)
@form('hours per unit') 
def hrs(t):
    for m in re.finditer(r'\b\d+[ ]hours[ ]per[ ]week(/)\d+[ ]hours[ ]per[ ]month\b',t): yield m.start(1)
@form('footnote star')  # joined to the word or number before it, a space behind it
def star(t):
    for m in re.finditer(r'(?<=[\w%])\*+(?=\s)',t): yield from range(m.start(),m.end())
@form('volume header')  # 10/24 VOLUME V, PART XXIV, PAGE 16
def vol(t):
    for m in re.finditer(r'\b\d\d(/)\d\d\s+VOLUME\s+[IVXLC]+,\s+PART\s+[IVXLC]+,\s+PAGE\s+\d+\b',t): yield m.start(1)
@form('rule number and title')  # 414-175-0005 – Application for: a code of three groups, a dash, a capitalised title
def rule(t):
    for m in re.finditer(r'\b\d+-\d+-\d+\s+([–−-])\s+(?=[A-Z][A-Za-z]+\b)',t): yield m.start(1)
@form('range')       # a dash between two numbers when the first is the smaller one
def rng(t):
    for m in re.finditer(r'(?<![\w.$,-])(\$?\d[\d,]*(?:\.\d+)*)\s*([–−-])\s*(\$?\d[\d,]*(?:\.\d+)*)(?![\w-])',t):
        a,b=m[1],m[3]
        try: ok=num(a)<num(b)
        except ValueError: ok=[int(x) for x in re.findall(r'\d+',a)]<[int(x) for x in re.findall(r'\d+',b)] and a.count('.')==b.count('.')>1
        if ok: yield m.start(2)
@form('page label')  # 385.11 – Page 16
def page(t):
    for m in re.finditer(r'(?<=\d)\s+([–−-])\s+Page\s+\d+\b',t): yield m.start(1)
@form('form code')   # FORM NUMBER - 032-03-1100
def fcode(t):
    for m in re.finditer(r'(?<=[A-Za-z])\s+([–−-])\s+(?=\d+-\d+-\d+)',t): yield m.start(1)
@form('named document')  # SF 54717 – STATEMENT, SSA 5028 - Receipt of: an agency's capital letters, a number of 3 digits or more, a dash, a capitalised title
def doc(t):
    for m in re.finditer(r'\b[A-Z]{2,}[ -]\d{3,}[A-Z]?\s+([–−-])\s+(?=[A-Z][A-Za-z]+\b)',t): yield m.start(1)
    for m in re.finditer(r'\b([A-Z]{2,})\s\d{3,}\s*([–−-])\s*\1\s\d{3,}\b',t): yield m.start(2)
@form('N+ people')   # 6+ Person: the plus joined to the number, then a space and a word
def nplus(t):
    for m in re.finditer(r'(?<![\d.,$])\d{1,2}(\+)\s+(?=(?:Person|Persons|Members|people|persons|members|AG|years)\b)',t): yield m.start(1)
@form('button names')  # 'Save + Continue'
def button(t):
    for m in re.finditer(r"['‘“\"][A-Z][A-Za-z ]*(\+)[ ][A-Z][A-Za-z ]*['’”\"]",t): yield m.start(1)
@form('less than')   # "$2,000 or less for", "less SNAP than", "less frequently than": a comparison
def less(t):
    for m in re.finditer(r'\bor\s+(less)\b|\b(less)(?=(?:\s+[A-Za-z-]+){1,3}\s+than\b)|\b(?:a|more or)\s+(less)\b',t,re.I):
        k=next(i for i in (1,2,3) if m[i]); yield from range(m.start(k),m.end(k))
@form('Plus in a name')  # JOBS Plus work experience: a capital Plus after a name and before a small-letter word, or JOBS-like capitals before it
def plus(t):
    for m in re.finditer(r'(?<=[A-Z]{2}\s)(Plus)(?=\s)',t): yield from range(m.start(1),m.end(1))
def mask(t):
    if EQ.search(t): return t,[]
    c=list(t); used=[]
    for n,f in F:
        h=list(f(t))
        if h: used.append(n)
        for i in h: c[i]=';' if t[i] in '/•·*+–−-' else 'x'
    return ''.join(c),used
