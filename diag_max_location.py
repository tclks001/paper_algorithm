"""
诊断：全局最大外接圆（ConvexHull Delaunay）究竟长在哪里？
分类：面心内部 / 二十面体棱附近 / 二十面体顶点(12缺陷)附近。
同时对比"面内小三角形最大外接圆"(热力图口径)的位置。
"""
import numpy as np, math
from scipy.spatial import ConvexHull, cKDTree
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
Rc=math.sqrt(1+phi*phi); V=dots/Rc
faces=[[0,4,8],[1,4,10],[2,5,8],[3,5,10],
       [0,6,9],[1,6,11],[2,7,9],[3,7,11],
       [0,2,8],[0,2,9],[1,3,10],[1,3,11],
       [4,6,0],[4,6,1],[5,7,2],[5,7,3],
       [8,10,4],[8,10,5],[9,11,6],[9,11,7]]
def normalize(v): return v/np.linalg.norm(v)
def angle(a,b): return float(np.arccos(np.clip(np.dot(normalize(a),normalize(b)),-1,1)))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-12: return a.copy()
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a+math.sin(t*th)/s*b)
def gen(n):
    pts=[]
    for f in faces:
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3))
    seen={}
    for p in pts: seen.setdefault(tuple(np.round(p,9)),p)
    return np.array(list(seen.values()))
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a); s=(aa+bb+cc)/2
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    return 0.0 if val<=0 else 2*math.atan(math.sqrt(val))

n=27; P=gen(n)
hull=ConvexHull(P)
maxr=0; maxt=None
for tri in hull.simplices:
    r=sph_circumradius(P[tri[0]],P[tri[1]],P[tri[2]])
    if r>maxr: maxr=r; maxt=tri
print(f"全局最大外接圆 ρ_max = {math.degrees(maxr):.6f}°")
# 分类 maxt 的三个顶点
treeV=cKDTree(V)  # 20面体顶点
faceC=np.array([normalize(V[f[0]]+V[f[1]]+V[f[2]]) for f in faces])
for idx in maxt:
    p=P[idx]
    dV=min(angle(p,V[k]) for k in range(12))     # 到最近二十面体顶点
    dF=min(angle(p,faceC[k]) for k in range(20)) # 到最近面心
    # 到最近棱(两顶点中点)
    dE=min(angle(p,normalize(V[e1]+V[e2])) for k in range(12) for e1,e2 in [(k,(k+1)%12)] )  # 粗略
    print(f"  顶点#{idx}: 到20面体顶点最小角={math.degrees(dV):.3f}°, 到面心最小角={math.degrees(dF):.3f}°")

# 面内小三角形最大外接圆(热力图口径)：仅在每个面内用(i,j)三角格
def face_small_max(n):
    mx=0; where=None
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        sm={}
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                sm[(i,j)]=normalize(s1+s2+s3)
        for i in range(n):
            for j in range(i+1):
                p1=sm[(i,j)]; p2=sm[(i+1,j)]; p3=sm[(i+1,j+1)]
                r=sph_circumradius(p1,p2,p3)
                if r>mx: mx=r; where=(fi,i,j,'up')
                p1=sm[(i,j)]; p2=sm[(i,j+1)]; p3=sm[(i+1,j+1)]
                r=sph_circumradius(p1,p2,p3)
                if r>mx: mx=r; where=(fi,i,j,'down')
    return mx,where
mx_in,where_in=face_small_max(n)
print(f"面内小三角形最大外接圆(热力图口径) = {math.degrees(mx_in):.6f}°  位置={where_in}")
print(f"对比：全局 ρ_max={math.degrees(maxr):.6f}°  vs  面内最大={math.degrees(mx_in):.6f}°")
