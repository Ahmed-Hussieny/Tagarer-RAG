import sqlite3,re,random,json,os,sys,hashlib
sys.dont_write_bytecode=True;sys.path.insert(0,os.path.expanduser("~/mnt/Tagarer-AI-Full/code/backend"))
from app.core.report_library import norm
S={"economy":r"اقتصاد|الناتج المحلي|gdp|econom","inflation":r"تضخم|اسعار المستهلك|الارقام القياسية|inflation|النقد","labor":r"سوق العمل|القوى العاملة|توظيف|بطالة|labor|الموارد البشرية","realestate":r"عقار|اسكان|مساكن|real estate|housing","tourism":r"سياح|فنادق|tourism|ترفيه","health":r"صح[يةه]|مستشفى|health|وفيات","education":r"تعليم|جامعة|مدارس|education|طلاب","investment":r"استثمار|سوق المالية|تداول|invest|جريء","government":r"ميزانية|المالية العامة|وزارة المالية|budget|رقمية|انفاق","population":r"سكان|تعداد|المراة|الشباب|المسنين|النوع الاجتماعي","trade_industry":r"تجارة|صناع|صادرات|تعدين|trade|industr","energy":r"طاقة|كهرباء|نفط|بترول|كابسارك|energy|oil"}
d=sqlite3.connect("file:"+sys.argv[1]+"?mode=ro&immutable=1",uri=True)
docs=d.execute("select id,title,year,source,category from docs").fetchall()
R=random.Random(20261230);used=set();out=[]
for s,rx in S.items():
    c=[x for x in docs if re.search(rx,norm(x[1])) and x[0] not in used];R.shuffle(c);n=0
    for x in c:
        if n>=13:break
        pp={}
        for pg,b in d.execute("select page,body from passages where doc=? order by part",(x[0],)):pp.setdefault(pg,[]).append(b)
        ok=[]
        for pg,bs in pp.items():
            t=" ".join(bs);nt=norm(t)
            if pg>2 and len(re.findall(r"\d[\d.,٬٫]*\s*(?:%|٪|مليون|مليار|الف|million|billion|percent)",nt))>=2 and 50<len(t.split())<600:ok.append((pg,bs))
        if not ok:continue
        pg,bs=R.choice(ok);used.add(x[0]);n+=1
        out.append(dict(k=len(out),sector=s,doc=x[0],title=x[1],page=pg))
o=[]
for l in open(sys.argv[2],encoding='utf8'):
    k,t,q,n=l.rstrip('\n').split('|');x=out[int(k)]
    o.append(dict(id=f"Q{int(k):03d}",split="dev" if int(k)%5 in(0,1) else "heldout",sector=x['sector'],type=t.split('-')[0],lang="en" if t.endswith('-en') else "ar",question=q,need=n.split(';'),doc=x['doc'],title=x['title'],page=x['page']))
b=json.dumps(o,ensure_ascii=False,indent=1).encode();open(sys.argv[3],'wb').write(b);print(len(o),hashlib.sha256(b).hexdigest())
