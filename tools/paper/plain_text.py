# strip LaTeX to plain paragraphs for the prose tools; report paragraph/sentence length
import re,sys,statistics as st
t=open(sys.argv[1]).read()
t=t[t.index(r'\section{Introduction}'):t.index(r'\section*{CRediT') if r'\section*{CRediT' in t else t.index(r'\bibliography{')]
t=re.sub(r'(?<!\\)%.*','',t)
t=re.sub(r'\\begin\{(table\*?|figure\*?|equation\*?|align\*?|tikzpicture)\}.*?\\end\{\1\}','',t,flags=re.S)
sec=[];out=[]
cur=''
for p in re.split(r'\n\s*\n|(?=\\paragraph\{)|(?=\\item)|(?=\\rqanswer)',t):
    m=re.search(r'\\(?:sub)?section\{([^}]*)\}',p)
    if m: cur=m[1]
    p=re.sub(r'\\(?:sub)*section\*?\{[^}]*\}|\\label\{[^}]*\}|\\(begin|end)\{[^}]*\}(\[[^]]*\])?','',p)
    p=re.sub(r'~?\\cite[tp]?\{[^}]*\}','',p); p=re.sub(r'\\ref\{[^}]*\}','1',p)
    p=re.sub(r'\$[^$]*\$','X',p); p=p.replace(r'\%','%').replace('~',' ')
    for _ in range(4): p=re.sub(r'\\[a-zA-Z]+\*?(\[[^]]*\])?\{([^{}]*)\}',r'\2',p)
    p=re.sub(r'\\[a-zA-Z]+|[{}\\]|``|\'\'','',p); p=re.sub(r'\s+',' ',p).strip()
    if len(p.split())>=20: out.append((cur,p))
open(sys.argv[2],'w').write('\n\n'.join(p for _,p in out))
L=[len(p.split()) for _,p in out]
S=[len(s.split()) for _,p in out for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])',p)]
print('paragraphs',len(L),'median',st.median(L),'over150',sum(x>150 for x in L),'over200',sum(x>200 for x in L),'max',max(L))
print('sentences',len(S),'median',st.median(S),'over30',sum(x>30 for x in S),'over40',sum(x>40 for x in S),'max',max(S))
for n,(c,p) in sorted(zip(L,out),key=lambda x:-x[0])[:12]: print(n,'|',c,'|',p[:60],'| numbers:',len(re.findall(r'\d[\d.,]*%?',p)))
