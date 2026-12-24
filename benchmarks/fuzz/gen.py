"""Generate a fuzz corpus: python3 benchmarks/fuzz/gen.py OUT_DIR SEED [--big]. Run by benchmarks/fuzz/run.sh.

Targets what fixed corpora miss: whitespace runs crossing 64-byte SIMD windows, tabs,
contractions, digit runs and non-ASCII neighbours. --big adds enough distinct long pieces
to fill the session token pools and exercise recycling.
"""
import random,sys,json,os
from pathlib import Path
os.makedirs(sys.argv[1]+"/corpus",exist_ok=True)
H=sys.argv[1]+"/corpus/"; random.seed(int(sys.argv[2]))
w=lambda n,t:open(H+n+'.txt','w',encoding='utf8',newline='').write(t)
# newline + long blank run + newline at every window offset
a="".join("a"*k+"\n"+" "*j+"\n"+"foo bar\n" for k in range(0,66,3) for j in range(1,70,5))
al=[" ","  ","    ","\n","\n\n","\t","\t\t","\r\n","'","'s","'S","'re","'VE","'ll","'t","'d'","'start","'really","don't","it's'","1","12","123","1234","1234567890","0x00ff12","a","The"," the"," foo","foo_bar","ABC","(","{","}();","==","//"," (","\"'","';\n","é"," ","\x0b","\x0c","e\u0301","\u0323\u0307","\u1112\u1161\u11ab","ก็","中","٣"," \n","  \n","\t\n","\n\t\t"," "*20,"\n"+" "*30]
f=lambda n,p:"".join(random.choice(al if random.random()<p else al[:-19]) for _ in range(n))
w('short_prompt',a); w('medium_code',f(40000,0)); big="".join(random.choice(["".join(random.choices("abcdefghijklmnopqrstuvwxyz",k=random.randrange(3,40))),"".join(chr(random.randrange(0x4e00,0x9fa5)) for _ in range(random.randrange(6,30)))])+random.choice([" ","\n","\t",". "]) for _ in range(60000)) if "--big" in sys.argv else ""
w('long_context',f(60000,.3)+big); w('multilingual',f(40000,1))
# plus many short edge strings
json.dump(json.load(open(Path(__file__).resolve().parents[1] / 'data/corpus/edge_cases.json'))+[f(random.randrange(1,60),1) for _ in range(3000)],open(H+'edge_cases.json','w'))
