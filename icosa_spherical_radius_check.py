"""
精确球覆盖半径校验：平面Heron近似 vs 真实球面外接圆半径
=================================================================
目的：确认 slerp(测地线) 细分在 N=27 / N=28 时，真实球面覆盖半径是否
      真的小于等于目标 1.5°。平面Heron会把球面三角形当平面算，对~2.3°的
      小三角会略微低估真实球面外接圆半径，故需球面三角校正。
球面外接圆半径公式(角量, 单位球):
      tan(r/2) = sqrt( sin(s-a) sin(s-b) sin(s-c) / sin(s) ),  s=(a+b+c)/2
"""
import numpy as np, math

phi = (1+5**0.5)/2
Vr = [(0,1,phi),(0,1,-phi),(0,-1,phi),(0,-1,-phi),
      (1,phi,0),(1,-phi,0),(-1,phi,0),(-1,-phi,0),
      (phi,0,1),(phi,0,-1),(-phi,0,1),(-phi,0,-1)]
Rc = math.sqrt(1+phi*phi)
V = [np.array(v)/Rc for v in Vr]
faces = [[0,2,8]]  # 一个真实等边三角形面，由对称性代表全局

def normalize(v): return v/np.linalg.norm(v)
def angle(a,b): return math.acos(np.clip(np.dot(a,b),-1,1))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-8: return a
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a + math.sin(t*th)/s*b)

def sph_circumradius(a,b,c):
    """球面三角形外接圆(角)半径; a,b,c 为三边大圆角(弧度)"""
    ss=(a+b+c)/2.0
    # tan(r/2)^2 = sin(s-a)sin(s-b)sin(s-c)/sin(s)
    val = math.sin(ss-a)*math.sin(ss-b)*math.sin(ss-c)/math.sin(ss)
    if val<=0: return 0.0
    return 2.0*math.atan(math.sqrt(val))

def planar_circumradius(a,b,c):
    ss=(a+b+c)/2.0
    area=math.sqrt(max(ss*(ss-a)*(ss-b)*(ss-c),0.0))
    return a*b*c/(4*area) if area>0 else 0.0

def max_circumradius(N, method='slerp'):
    a,b,c = V[faces[0][0]],V[faces[0][1]],V[faces[0][2]]
    ab=[slerp(a,b,i/N) for i in range(N+1)]
    bc=[slerp(b,c,i/N) for i in range(N+1)]
    ca=[slerp(c,a,i/N) for i in range(N+1)]
    pts={}
    for i in range(N+1):
        for j in range(i+1):
            s1=slerp(ab[i],ca[N-i],0 if i==0 else j/i)
            s2=slerp(ca[N-j],bc[j],0 if N-j==0 else (i-j)/(N-j))
            s3=slerp(bc[N-i+j],ab[i-j],0 if N-i+j==0 else (N-i)/(N-i+j))
            pts[(i,j)]=normalize(s1+s2+s3)
    maxp=0.0; maxs=0.0
    for i in range(N):
        for j in range(i+1):
            p1,p2,p3=pts[(i,j)],pts[(i+1,j)],pts[(i+1,j+1)]
            aa,bb,cc=angle(p1,p2),angle(p2,p3),angle(p3,p1)
            rp=planar_circumradius(aa,bb,cc)
            rs=sph_circumradius(aa,bb,cc)
            maxp=max(maxp,rp); maxs=max(maxs,rs)
    return maxp,maxs

print(f"{'N':>4} {'M=10N^2+2':>10} {'平面Heron(°)':>12} {'真实球面(°)':>12} {'球面≤1.5?':>10}")
for N in (26,27,28,29):
    rp,rs=max_circumradius(N)
    print(f"{N:>4} {10*N*N+2:>10} {math.degrees(rp):>12.4f} {math.degrees(rs):>12.4f} {'YES' if math.degrees(rs)<=1.5 else 'NO':>10}")
print("\n注：真实球面外接圆半径 > 平面Heron近似，因球面三角更'鼓'。")
print("若真实球面半径>1.5°，则 N=27 不能严格保证1.5°覆盖，需 N=28(M=7842)。")
