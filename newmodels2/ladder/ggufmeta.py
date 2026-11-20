#!/usr/bin/env python3
"""Print identity fields from GGUF headers. usage: ggufmeta.py FILE..."""
import struct, sys
T = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
FT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',7:'Q8_0',8:'Q5_0',9:'Q5_1',10:'Q2_K',11:'Q3_K_S',12:'Q3_K_M',13:'Q3_K_L',14:'Q4_K_S',15:'Q4_K_M',16:'Q5_K_S',17:'Q5_K_M',18:'Q6_K',19:'IQ2_XXS',20:'IQ2_XS',21:'Q2_K_S',22:'IQ3_XS',23:'IQ3_XXS',24:'IQ1_S',25:'IQ4_NL',26:'IQ3_S',27:'IQ3_M',28:'IQ2_S',29:'IQ2_M',30:'IQ4_XS',31:'IQ1_M',32:'BF16'}
WANT = ('general.architecture','general.name','general.basename','general.size_label','general.finetune','general.quantized_by','general.file_type','general.license','general.base_model.0.name','general.base_model.0.organization','general.organization','general.parameter_count')
def rs(f):
    n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
def rv(f, t, keep=True):
    if t == 8: return rs(f)
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        if et in T and et != 8:
            f.seek(struct.calcsize(T[et]) * n, 1); return '[%d]' % n
        for _ in range(n): rv(f, et)
        return '[%d]' % n
    return struct.unpack(T[t], f.read(struct.calcsize(T[t])))[0]
for p in sys.argv[1:]:
    with open(p, 'rb') as f:
        if f.read(4) != b'GGUF': print(p, 'NOT GGUF'); continue
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20)); out = {}; tmpl = None
        for _ in range(nkv):
            k = rs(f); t, = struct.unpack('<I', f.read(4)); v = rv(f, t)
            if k in WANT or k.endswith('.context_length') or k.endswith('.block_count'): out[k] = v
            if k == 'tokenizer.chat_template': tmpl = v
        if 'general.file_type' in out: out['general.file_type'] = FT.get(out['general.file_type'], out['general.file_type'])
        out['thinking_switch_in_template'] = bool(tmpl and 'enable_thinking' in tmpl)
        out['template_mentions_think'] = bool(tmpl and 'think' in tmpl)
        print(p.split('/')[-1]); [print('   %s = %s' % (k, out[k])) for k in sorted(out)]
