import struct,sys,collections
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',39:'MXFP4'}
f=open(sys.argv[1],'rb')
def r(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def s():n=r('Q');return f.read(n).decode('utf8','replace')
def val(t):
    if t==8:return s()
    if t==9:
        at=r('I');n=r('Q')
        if at==8:
            for _ in range(n):s()
            return f'[str x{n}]'
        sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[at];f.read(sz*n);return f'[arr t{at} x{n}]'
    fm={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t];return r(fm)
assert f.read(4)==b'GGUF';ver=r('I');nt=r('Q');nkv=r('Q')
for _ in range(nkv):
    k=s();t=r('I');v=val(t)
    if not k.startswith('tokenizer.chat'):print(k,'=',v)
cnt=collections.Counter();tens=[]
for _ in range(nt):
    n=s();nd=r('I');ne=[r('Q') for _ in range(nd)];ty=r('I');off=r('Q');tens.append((n,ne,T.get(ty,ty),off))
for n,ne,ty,off in tens:
    if n.startswith('blk.') and not n.startswith(('blk.0.','blk.1.')):cnt[(n.split('.',2)[2],ty)]+=1;continue
    print(n,ne,ty)
for k,v in sorted(cnt.items()):print('  other layers',k,v)
print('data start align', f.tell())
