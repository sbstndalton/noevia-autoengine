import yaml,glob,sys,subprocess,collections
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.yaml')):
    d=yaml.safe_load(open(f))
    for k in d.get('kernels',[]):
        e=k.get('execution_env',{})
        sp=sum(b.get('size',0) for b in k.get('per_thread_memory_buffers',[]) or [] if b.get('usage')=='spill_fill_space')
        pr=sum(b.get('size',0) for b in k.get('per_thread_memory_buffers',[]) or [] if b.get('usage')=='private_space')
        rows.append((k['name'],e.get('simd_size'),e.get('grf_count'),e.get('spill_size',0) or 0,sp,e.get('private_size',0) or 0,pr,e.get('has_stack_calls',False)))
dm=subprocess.run(['c++filt'],input='\n'.join(r[0] for r in rows),capture_output=True,text=True).stdout.splitlines()
out=[(d,)+r[1:] for d,r in zip(dm,rows)]
import json; json.dump(out,open(sys.argv[2],'w'))
c=collections.Counter((r[1],r[2]) for r in out); print('kernels',len(out),'(simd,grf):',dict(c))
print('spill_size>0:',sum(1 for r in out if r[3]>0),' spill_fill buffer>0:',sum(1 for r in out if r[4]>0),' stack calls:',sum(1 for r in out if r[7]))
