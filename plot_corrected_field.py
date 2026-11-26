"""把 corrected_sextant_n27.csv 的位移场画成 2D 1/6 三角形展开 quiver，
直观对照用户的手绘示意图：内部箭头朝面心(径向)，边缘箭头沿边(切向)。"""
import csv, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

d=[]; m=[]; p=[]; a=[]
for row in csv.DictReader(open("E:/毕业论文/算法/corrected_sextant_n27.csv")):
    d.append(float(row["dev_deg"])); m.append(float(row["m_deg"]))
    p.append(float(row["psi_deg"])); a.append(float(row["az_deg"]))
d=np.array(d); m=np.array(m); p=np.radians(p); a=np.radians(a)

# 极坐标(面心为原点)展开为 2D
X=d*np.cos(a); Y=d*np.sin(a)
# 位移方向(笛卡尔)：内向径向=-e_dev, 切向=e_az
ex=np.cos(a); ey=np.sin(a)          # 外向径向
etx=-np.sin(a); ety=np.cos(a)       # 切向(CCW)
cpsi=np.cos(p); spsi=np.sin(p)
# 实际位移单位向量 = cos(psi)*(-e_dev) + sin(psi)*e_az
ux=-cpsi*ex + spsi*etx
uy=-cpsi*ey + spsi*ety
SCALE=30.0
U=m*SCALE*ux; Vv=m*SCALE*uy

fig,ax=plt.subplots(figsize=(7,6))
# 背景：用 |psi| 着色，蓝=径向(内部) 红=切向(边缘)
colors=np.abs(np.degrees(p))
ax.quiver(X,Y,U,Vv,colors,cmap="coolwarm",angles="xy",scale_units="xy",scale=1.0,width=0.004,clim=(0,90))
# 面心原点
ax.plot(0,0,"k*",ms=12,label="face center")
ax.set_xlabel("x (°)  [1/6 fundamental domain, unwrapped]")
ax.set_ylabel("y (°)")
ax.set_title("Corrected displacement field (1/6 domain)\nblue=radial(toward center), red=tangential(along edge)\narrow length scaled ×30 for visibility")
ax.set_aspect("equal"); ax.grid(alpha=.3)
fig.colorbar(ax.collections[0],label="|ψ| (°): 0=radial, 90=tangential")
fig.tight_layout(); fig.savefig("E:/毕业论文/算法/fig_movefield_corrected_2d.png",dpi=140)
print("[出图] fig_movefield_corrected_2d.png  (点数=%d)"%len(d))
