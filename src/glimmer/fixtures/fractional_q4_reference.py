#!/usr/bin/env python3
"""Scalar synthetic oracle, Python standard library only. Not a model implementation.
All inputs finite; float16 scales are rounded before code generation. Dot identity
uses pre-BF16 dequant grid and fsum, NOT a claim of bit-exact model arithmetic.
"""
import json, math, pathlib, struct, random
def f16(x): return struct.unpack('<e',struct.pack('<e',x))[0]
def f32(x): return struct.unpack('<f',struct.pack('<f',x))[0]
def bf16_bits(x):
    u=struct.unpack('<I',struct.pack('<f',x))[0]
    return ((u+0x7fff+((u>>16)&1))>>16)&0xffff
def pack(q):
    assert len(q)%2==0 and all(0<=v<=15 for v in q)
    return bytes(q[i]|(q[i+1]<<4) for i in range(0,len(q),2))
def unpack(p): return [v for b in p for v in (b&15,b>>4)]
def frac_quant(x):
    low,high=min(x),max(x);span=high-low if high>low else abs(high)
    s=f16(max(span/15,2**-24));o=f16(low/s)
    return [min(15,max(0,round(f32(f32(v/s)-o)))) for v in x],s,o
def a8(x):
    s=f16(max(max(map(abs,x))/127,2**-24))
    return [min(127,max(-127,round(f32(v/s)))) for v in x],s
def dot(q,a,s,o,sa):
    return sa*s*(sum(i*j for i,j in zip(q,a))+o*sum(a))
def deq_bf16(q,s,o):return [bf16_bits(f32(f32(v+o)*s)) for v in q]
def main():
    rng=random.Random(20261220)
    checks=[]
    for n in (32,256):
        for name,x in [('zero',[0.0]*n),('constant_pos',[0.5]*n),('constant_neg',[-0.5]*n),('signed_ramp',[(i-n/2)/97 for i in range(n)]),('positive_only',[rng.uniform(0.1,2) for _ in range(n)]),('negative_only',[rng.uniform(-3,-0.1) for _ in range(n)])]:
            x=[f32(v) for v in x];q,s,o=frac_quant(x);p=pack(q);assert unpack(p)==q
            a,sa=a8([f32(rng.uniform(-2,2)) for _ in range(n)])
            d=dot(q,a,s,o,sa)
            direct=math.fsum((v+o)*s*z*sa for v,z in zip(q,a))
            assert math.isclose(d,direct,rel_tol=1e-12,abs_tol=1e-11)
            checks.append(dict(name=name,group_size=n,input_fp32=x,packed_hex=p.hex(),weight_scale_f16=s,weight_offset_f16=o,codes=q,dequant_bf16_hex=[f'{x:04x}' for x in deq_bf16(q,s,o)],activation_codes=a,activation_scale_f16=sa,sum_a=sum(a),int_dot=sum(i*j for i,j in zip(q,a)),dot_grid_fp64=d))
    # Explicit nibble sentinel and RTNE, FP16 floor check.
    assert pack([0,15,1,14])==bytes.fromhex('f0e1')
    assert [round(x) for x in [0.5,1.5,2.5,-0.5,-1.5]]==[0,2,2,0,-2]
    assert a8([0.0]*256)==([0]*256,2**-24)
    out=pathlib.Path(__file__).with_name('synthetic_vectors.json')
    out.write_text(json.dumps({'note':'Synthetic group-level unit test vectors, not actual model weights. Dot tests use pre-BF16 grid; reference implementation must also test BF16 round boundaries and trained end-to-end results. Group 32 cases exercise same fractional formula for global KV. A8 codes are independent group-local synthetic test data, real activations share one scale per whole token.','nibble_sentinel':'f0e1','cases':checks},indent=2)+'\n')
    print('PASS',len(checks),'synthetic cases')
if __name__=='__main__':main()
