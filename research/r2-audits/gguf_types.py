import sys,struct,re,collections
T={0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',42:'Q2_0'}
f=open(sys.argv[1],'rb')
def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))
def s(): n,=rd('Q'); return f.read(n).decode('utf-8','replace')
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: s()
    elif t==9:
        et,n=rd('IQ')
        if et==8:
            for _ in range(n): s()
        else: f.seek(SZ[et]*n,1)
    else: f.seek(SZ[t],1)
assert f.read(4)==b'GGUF'; v,=rd('I'); nt,nkv=rd('QQ')
for _ in range(nkv): s(); t,=rd('I'); val(t)
by=collections.defaultdict(dict)
for _ in range(nt):
    name=s(); nd,=rd('I'); rd('Q'*nd); ty,=rd('I'); rd('Q')
    m=re.match(r'blk\.(\d+)\.ffn_(up|gate|down)_exps\.weight',name)
    if m: by[int(m.group(1))][m.group(2)]=T.get(ty,str(ty))
print(len(by),'MoE layers in this shard')
print(collections.Counter((v.get('gate'),v.get('up'),v.get('down')) for v in by.values()))
for l in sorted(by): print(l,by[l])
