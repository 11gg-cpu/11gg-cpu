import sys, numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
d["lsales"]=np.log(d.sales); d["lad"]=np.log(d.ad_expenditure); d["lnc"]=np.log(d.new_customers)
d["t"]=d.day-90.5  # centred at the cutoff (day 90 | day 91)

# --- plots
fig,ax=plt.subplots(figsize=(10,5))
for c,g in d.groupby("city"):
    tr=g.treated.iloc[0]==1
    ax.plot(g.day,g.sales/1000,lw=1.6 if tr else .8,color=("C3" if c==1 else "C1") if tr else "0.65",
            label=f"City {c} (treated)" if tr else ("Control cities 3-12" if c==3 else None),zorder=3 if tr else 1)
ax.axvline(90.5,ls="--",color="k");ax.set_xlabel("Day");ax.set_ylabel("Daily sales (thousand)");ax.legend();ax.set_title("Daily sales, all 12 cities")
fig.tight_layout();fig.savefig(f"{out}/fig_all.pdf")
fig,ax=plt.subplots(figsize=(10,5))
for c,col in [(1,"C3"),(2,"C1")]:
    g=d[d.city==c];ax.plot(g.day,g.sales/1000,color=col,label=f"City {c}")
    ax.plot(g.day,g.sales.rolling(7,center=True).mean()/1000,color=col,lw=2.5,alpha=.5)
ax.axvline(90.5,ls="--",color="k");ax.set_xlabel("Day");ax.set_ylabel("Daily sales (thousand)");ax.legend();ax.set_title("Daily sales, treated cities (thick = 7-day moving average)")
fig.tight_layout();fig.savefig(f"{out}/fig_treated.pdf")
# average treated vs control
fig,ax=plt.subplots(figsize=(10,4.5))
m=d.groupby(["day","treated"]).sales.mean().unstack()/1000
ax.plot(m.index,m[1],color="C3",label="Treated avg (cities 1-2)");ax.plot(m.index,m[0],color="0.4",label="Control avg (cities 3-12)")
ax.axvline(90.5,ls="--",color="k");ax.set_xlabel("Day");ax.set_ylabel("Avg daily sales (thousand)");ax.legend();fig.tight_layout();fig.savefig(f"{out}/fig_avg.pdf")
# covariates
fig,axs=plt.subplots(1,2,figsize=(10,3.6))
for v,a,lab in [("new_customers",axs[0],"New customers"),("ad_expenditure",axs[1],"Ad spend (1K$)")]:
    m=d.groupby(["day","treated"])[v].mean().unstack()
    a.plot(m.index,m[1],color="C3",label="Treated");a.plot(m.index,m[0],color="0.4",label="Control");a.axvline(90.5,ls="--",color="k");a.set_title(lab);a.legend()
fig.tight_layout();fig.savefig(f"{out}/fig_cov.pdf")
fig,ax=plt.subplots(figsize=(6,3.5))
order=["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]
(d.groupby("dayofweek").lsales.mean()-d.lsales.mean()).reindex(order).plot.bar(ax=ax,color="C0");ax.set_ylabel("mean log sales (demeaned)");fig.tight_layout();fig.savefig(f"{out}/fig_dow.pdf")

# --- descriptive
print(d.groupby(["city","after"]).sales.mean().unstack().assign(pct=lambda x:100*(x[1]/x[0]-1)).round(1).to_string())
for v in ["new_customers","ad_expenditure"]:
    print(v, d.groupby(["treated","after"])[v].mean().round(2).to_dict())

# --- RDiT
base="lsales ~ after + t + I(t**2) + after:t + after:I(t**2) + lad + lnc + C(dayofweek, Treatment('monday'))"
specs={"main (r=2)":(base,None),"r=1":("lsales ~ after + t + after:t + lad + lnc + C(dayofweek, Treatment('monday'))",None),
       "r=3":(base+" + I(t**3)+after:I(t**3)",None),"no controls (r=2)":("lsales ~ after + t + I(t**2) + after:t + after:I(t**2)",None),
       "donut drop 91-93":(base,lambda g:g[~g.day.between(91,93)]),"bw +-30 days, r=1":("lsales ~ after + t + after:t + lad + lnc + C(dayofweek, Treatment('monday'))",lambda g:g[g.t.abs()<30]),
       "delayed cutoff day 94":("lsales ~ after3 + t3 + I(t3**2) + after3:t3 + after3:I(t3**2) + lad + lnc + C(dayofweek, Treatment('monday'))",None)}
d["after3"]=(d.day>=94).astype(int); d["t3"]=d.day-93.5
res={}
for c in [1,2]+list(range(3,13)):
    g=d[d.city==c]
    for k,(f,flt) in specs.items():
        gg=flt(g) if flt else g
        r=smf.ols(f,gg).fit(cov_type="HAC",cov_kwds={"maxlags":7})
        key="after3" if "after3" in f else "after"
        res[(c,k)]=(r.params[key],r.bse[key],r.pvalues[key],r.nobs,r.rsquared)
        if c in (1,2) and k=="main (r=2)":
            print(f"\n==== City {c} main ===="); print(r.summary().tables[1]); print("R2",r.rsquared)
            rn=smf.ols(f,gg).fit(); print("non-robust se after", rn.bse["after"])
            # fitted figure
            gg=gg.copy();gg["fit"]=r.fittedvalues
            # counterfactual trend: polynomial part only, w/o jump, at mean covariates
            p=r.params; X=gg.copy();
            pre=p["Intercept"]+p["t"]*X.t+p["I(t ** 2)"]*X.t**2
            post=pre+X.after*(p["after"]+p["after:t"]*X.t+p["after:I(t ** 2)"]*X.t**2)
            resid_cov=r.fittedvalues-post  # covariate+dow part
            adj=gg.lsales-(resid_cov-resid_cov.mean())
            fig,ax=plt.subplots(figsize=(8,4));ax.scatter(gg.day,adj,s=8,color="0.5",label="log sales (adj. for covariates & DOW)")
            ax.plot(gg.day[gg.after==0],(post+resid_cov.mean())[gg.after==0],color="C0",lw=2,label="fitted quadratic trend")
            ax.plot(gg.day[gg.after==1],(post+resid_cov.mean())[gg.after==1],color="C0",lw=2)
            ax.axvline(90.5,ls="--",color="k");ax.set_title(f"RDiT fit, City {c}");ax.set_xlabel("Day");ax.legend();fig.tight_layout();fig.savefig(f"{out}/fig_rdit_c{c}.pdf")
print("\n=== delta estimates (HAC se) ===")
for (c,k),v in res.items():
    print(c,k,"delta=%.4f se=%.4f p=%.4g n=%d R2=%.3f  pct=%.2f"%(v+(100*(np.exp(v[0])-1),)))
