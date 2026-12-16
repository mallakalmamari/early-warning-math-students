"""Early warning for math students: baseline vs Models A, B, C.
Mallak Almamari, COMP6601, SQU. Data: student-mat.csv from UCI Student Performance (sep=";").
Run: python analysis.py student-mat.csv
"""
import numpy as np, pandas as pd, sys
df=pd.read_csv(sys.argv[1],sep=";")
print(df.shape, df.isna().sum().sum(), (df.G3==0).sum(), (df.G3<10).mean().round(3), df.G3.mean().round(2))
def run(d,tag):
    y=d.G3.values.astype(float)
    bg=d.drop(columns=["G1","G2","G3"])
    X0=pd.get_dummies(bg,drop_first=True).astype(float)
    sets={"A":X0,"B":X0.assign(G1=d.G1.values),"C":X0.assign(G1=d.G1.values,G2=d.G2.values)}
    res={k:{"rmse":[],"mae":[],"r2":[],"catch":[],"fa":[]} for k in ["Base","A","B","C"]}
    n=len(y)
    for s in range(20):
        r=np.random.default_rng(s); idx=r.permutation(n); tr,te=idx[:int(.8*n)],idx[int(.8*n):]
        for k in res:
            if k=="Base": p=np.full(len(te),y[tr].mean())
            else:
                X=sets[k].values; mu=X[tr].mean(0); sd=X[tr].std(0); sd[sd==0]=1
                Z=(X-mu)/sd; Z=np.c_[np.ones(n),Z]
                w=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; p=Z[te]@w
            e=y[te]-p; res[k]["rmse"].append(np.sqrt((e**2).mean())); res[k]["mae"].append(abs(e).mean())
            res[k]["r2"].append(1-(e**2).sum()/((y[te]-y[te].mean())**2).sum())
            fail=y[te]<10; flag=p<10
            res[k]["catch"].append(flag[fail].mean() if fail.any() else np.nan)
            res[k]["fa"].append((~fail[flag]).mean() if flag.any() else np.nan)
    print("\n",tag, "n=",n, "features A:",X0.shape[1])
    for k,v in res.items():
        print(k, " ".join(f"{m}={np.nanmean(a):.2f}±{np.nanstd(a):.2f}" for m,a in v.items()))
    return res
r=run(df,"ALL"); r2=run(df[df.G3>0],"NO_ZEROS")
for nm,R in [("ALL",r),("NOZ",r2)]:
    d=np.array(R["Base"]["rmse"])-np.array(R["A"]["rmse"]); print(nm,"A gain over base: mean",d.mean().round(3),"sd",d.std().round(3),"wins",(d>0).sum(),"/20", "pct",(d/np.array(R["Base"]["rmse"])).mean().round(3))
