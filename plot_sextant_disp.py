import numpy as np, math, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 正二十面体顶点（与 improve_corrected.py 一致）----
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
V=dots/math.sqrt(1+phi*phi)

# 取 face 0 = [0,4,8]；A=V[0](30°角/原始顶点), B=V[4], C=V[8]
A,B,C = V[0], V[4], V[8]
AB = B - A
n = np.cross(AB, C-A); n = n/np.linalg.norm(n)
e1 = AB/np.linalg.norm(AB)          # 沿棱 AB 方向（水平）
e2 = np.cross(n, e1); e2 = e2/np.linalg.norm(e2)  # 朝 C 方向（铅垂）

def to2d(X):
    v = X - A
    return np.array([float(np.dot(v,e1)), float(np.dot(v,e2))])

A2,B2,C2 = to2d(A), to2d(B), to2d(C)
F2 = to2d((A+B)/2.0)        # 棱中点 = 90° 角
G2 = to2d((A+B+C)/3.0)      # 面心   = 60° 角
xmid = F2[0]                # 短边 FG 是铅垂线 x = xmid

# ---- 读取修正后的点集（全部 7292 点，含 face_idx）----
rows=[]
with open("E:/毕业论文/算法/corrected_points_n27.csv") as f:
    for row in csv.DictReader(f):
        if int(row['face_idx'])==0:
            rows.append(row)
P0  = np.array([[float(r['x']),float(r['y']),float(r['z'])] for r in rows])
Popt= np.array([[float(r['x_opt']),float(r['y']),float(r['z_opt'])] for r in rows])

def bary(X):
    P=to2d(X)
    M=np.array([A2,B2,C2]).T
    bc=np.linalg.lstsq(np.vstack([M,[1,1,1]]), np.array([P[0],P[1],1.0]), rcond=None)[0]
    return bc
bcs=np.array([bary(p) for p in P0]); a,b,c=bcs[:,0],bcs[:,1],bcs[:,2]
# 1/6 三角形 (G,A,F)：a>=b>=c>=0
sel=(a>=b)&(b>=c)&(c>=-1e-9)
idx=np.where(sel)[0]

P02  = np.array([to2d(p) for p in P0])[idx]
Popt2= np.array([to2d(p) for p in Popt])[idx]
disp = Popt2 - P02

# 短边 FG 方向（铅垂），法向 = 水平
FGdir = G2 - F2; ulen=np.linalg.norm(FGdir); u=FGdir/ulen
perp = np.array([-u[1], u[0]])          # 水平法向（沿棱 AB）
along = disp @ u                         # 沿短边（朝面心）分量
offleg= disp @ perp                      # 离开短边（沿棱 AB，切向）分量

# 选“靠近短边 FG”的点
dist_to_FG = np.abs((P02 - F2) @ perp)   # 到铅垂短边的水平距离
near = dist_to_FG < 0.03
print(f"选中 1/6 三角形点数 = {len(idx)}，靠近短边点数 = {near.sum()}")
print(f"靠近短边的点：沿短边(朝面心)位移 max|along| = {np.abs(along[near]).max():.4f}")
print(f"靠近短边的点：离开短边(沿棱,切向)位移 max|offleg| = {np.abs(offleg[near]).max():.4f}")
print(f"靠近短边的点：|offleg|/|disp| 均值 = {np.mean(np.abs(offleg[near])/np.linalg.norm(disp[near],axis=1)):.3f}")
# 按离 F 的距离分段看 offleg
order=np.argsort(np.linalg.norm(P02[near]-F2,axis=1))
seg=4
print("\n  离棱中点F由近到远，4 段的平均 |offleg|(离开短边) / 总位移：")
brk=np.array_split(np.where(near)[0][order], seg)
for s in brk:
    print(f"    seg n={len(s):3d}  mean|offleg|={np.abs(offleg[s]).mean():.4f}  mean|along|={np.abs(along[s]).mean():.4f}")

# ---- 画图 ----
fig,ax=plt.subplots(figsize=(7.5,7.5))
tri=np.array([A2,F2,G2,A2])
ax.plot(tri[:,0],tri[:,1],'k-',lw=1.5)
ax.plot([F2[0],G2[0]],[F2[1],G2[1]],'k--',lw=2,label='short leg F->G (edge-mid -> face-center)')
ax.plot([A2[0],F2[0]],[A2[1],F2[1]],'gray',lw=1,alpha=.6)
ax.plot([A2[0],G2[0]],[A2[1],G2[1]],'gray',lw=1,alpha=.6)
ax.scatter(P02[:,0],P02[:,1],s=22,c='lightgray',edgecolors='gray',linewidths=.4,label='initial P0')
ax.scatter(Popt2[:,0],Popt2[:,1],s=12,c='blue',label='corrected Popt')
for i in range(len(idx)):
    ax.annotate('',xy=Popt2[i],xytext=P02[i],
                arrowprops=dict(arrowstyle='->',color='red',lw=.6,alpha=.75))
ax.scatter(P02[near,0],P02[near,1],s=70,facecolors='none',edgecolors='red',linewidths=1.3,label='near short leg')
# 参考标架
ax.annotate('',xy=(F2[0]+0.10,F2[1]),xytext=F2,
            arrowprops=dict(arrowstyle='->',color='green',lw=1.5))
ax.annotate('off-leg = along edge AB (tangential)',(F2[0]+0.11,F2[1]),
            textcoords='offset points',xytext=(4,2),fontsize=8,color='green')
ax.annotate('',xy=(F2[0],F2[1]+0.10),xytext=F2,
            arrowprops=dict(arrowstyle='->',color='purple',lw=1.5))
ax.annotate('along-leg = toward G (radial)',(F2[0],F2[1]+0.10),
            textcoords='offset points',xytext=(4,2),fontsize=8,color='purple')
ax.annotate('F (90deg, edge-mid)',F2,textcoords='offset points',xytext=(6,-4),fontsize=9)
ax.annotate('G (60deg, face-center)',G2,textcoords='offset points',xytext=(6,2),fontsize=9)
ax.annotate('A (30deg, vertex, fixed)',A2,textcoords='offset points',xytext=(4,2),fontsize=9)
ax.set_aspect('equal'); ax.set_title('N=27  face-0 sextant displacement field\nred arrow = P0->Popt ; red circles = near short leg')
ax.legend(loc='upper right',fontsize=8)

# 放大区：F 点附近
ix0,iy0 = F2[0]-0.10, F2[1]-0.02
axins=ax.inset_axes([0.62,0.62,0.34,0.34])
axins.plot(tri[:,0],tri[:,1],'k-',lw=1); axins.plot([F2[0],G2[0]],[F2[1],G2[1]],'k--',lw=2)
axins.scatter(P02[:,0],P02[:,1],s=30,c='lightgray',edgecolors='gray',linewidths=.4)
axins.scatter(Popt2[:,0],Popt2[:,1],s=16,c='blue')
for i in range(len(idx)):
    axins.annotate('',xy=Popt2[i],xytext=P02[i],arrowprops=dict(arrowstyle='->',color='red',lw=.8,alpha=.85))
axins.scatter(P02[near,0],P02[near,1],s=90,facecolors='none',edgecolors='red',linewidths=1.3)
axins.set_xlim(ix0,ix0+0.10); axins.set_ylim(iy0,iy0+0.10); axins.set_aspect('equal')
ax.indicate_inset_zoom(axins,edgecolor='red')
axins.set_title('zoom near F',fontsize=8)

fig.tight_layout(); fig.savefig("E:/毕业论文/算法/fig_sextant_disp.png",dpi=140)

# 近短边点逐点：实际角位移（修正归一化与索引 bug）
Cdir = (A+B+C); Cdir = Cdir/np.linalg.norm(Cdir)
near_idx = idx[near]                       # 同时落在 1/6 三角形且靠近短边的全局下标
P0n = P0[near_idx]; Poptn = Popt[near_idx]
ang3d = np.degrees(np.arccos(np.clip(np.sum(P0n*Poptn,axis=1),-1,1)))
devn  = np.degrees(np.arccos(np.clip(np.sum(P0n*Cdir,axis=1),-1,1)))
print("\n  近短边点逐点 (角位移单位=度; 位移在面平面内, |disp|≈sqrt(along²+offleg²)):")
pos = np.where(near)[0]
for k,i in enumerate(near_idx):
    p = pos[k]
    disp_deg = math.degrees(math.hypot(along[p], offleg[p]))
    print(f"    dist2F={np.linalg.norm(P02[p]-F2):.3f}  dev={devn[k]:.2f}deg"
          f"  |disp|={disp_deg:.4f}deg  along(朝面心)={math.degrees(along[p]):.4f}  offleg(沿棱)={math.degrees(offleg[p]):.4f}")
print("\n[出图] fig_sextant_disp.png")
