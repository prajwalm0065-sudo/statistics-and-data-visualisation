import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
D=sys.argv[1] if len(sys.argv)>1 else "../data"
def save(n): plt.tight_layout(); plt.savefig(f"images/{n}.png",dpi=90); plt.close("all")
from sklearn.linear_model import LinearRegression
from sklearn.metrics import *

def oe1():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from wordcloud import WordCloud
    df=pd.read_csv(f"{D}/sms.tsv",sep="\t",header=None,names=["label","message"],quoting=3)
    print(df.shape,df.isna().sum().sum(),df.label.value_counts().to_dict(),(df.label.value_counts(normalize=True)*100).round(2).to_dict())
    df.label.value_counts().plot.bar(title="Class distribution"); save("oe1_classes")
    fig,ax=plt.subplots(1,2,figsize=(11,4)); wf,wa=plt.subplots(1,2,figsize=(11,3.5))
    for i,c in enumerate(["spam","ham"]):
        v=CountVectorizer(stop_words="english"); m=v.fit_transform(df[df.label==c].message)
        top=pd.Series(np.asarray(m.sum(0)).ravel(),v.get_feature_names_out()).nlargest(10); print(c,top.to_dict())
        top[::-1].plot.barh(ax=ax[i],title=c)
        wa[i].imshow(WordCloud(width=600,height=350,background_color="white",random_state=42).generate(" ".join(df[df.label==c].message))); wa[i].axis("off"); wa[i].set_title(c)
    plt.figure(fig); fig.tight_layout(); fig.savefig("images/oe1_topwords.png",dpi=90); wf.savefig("images/oe1_wordclouds.png",dpi=90); plt.close("all")
    v=CountVectorizer(); m=v.fit_transform(["Win a free prize now","Get a free gift now","Are you coming home now"])
    print(pd.DataFrame(m.toarray(),columns=v.get_feature_names_out()).to_string())
    a,b,y,t=train_test_split(df.message,df.label,test_size=.2,random_state=42,stratify=df.label)
    v=CountVectorizer(); A=v.fit_transform(a); B=v.transform(b); nb=MultinomialNB().fit(A,y)
    print("priors",dict(zip(nb.classes_,np.exp(nb.class_log_prior_).round(4))))
    p=nb.predict(B); pr=nb.predict_proba(B)[:,1]
    print("acc prec rec f1",accuracy_score(t,p),precision_score(t,p,pos_label="spam"),recall_score(t,p,pos_label="spam"),f1_score(t,p,pos_label="spam"))
    print(classification_report(t,p,digits=4)); cm=confusion_matrix(t,p,labels=["ham","spam"]); print(cm)
    sns.heatmap(cm,annot=True,fmt="d",xticklabels=["ham","spam"],yticklabels=["ham","spam"]); plt.xlabel("Predicted");plt.ylabel("Actual"); save("oe1_confusion")
    for th in [.1,.3,.5,.7,.9]: print(th,confusion_matrix(t,np.where(pr>=th,"spam","ham"),labels=["ham","spam"]).ravel())
    s=np.linspace(.01,.99,99); plt.plot(s,.8*s/(.8*s+.1*(1-s)),label="posterior"); plt.plot(s,s,"--",label="prior"); plt.legend(); plt.xlabel("P(S)"); plt.ylabel("P(S|W)"); save("oe1_prior")
    print("post at .2",.16/(.16+.08))
    for w in ["free","love","ur"]: print(w,np.exp(nb.feature_log_prob_[:,v.vocabulary_[w]]))

def oe2():
    rng=np.random.default_rng(42)
    d=rng.poisson(3,365); print("poisson mean var",d.mean(),d.var(ddof=1))
    obs=np.array([(d==k).sum() for k in range(5)]+[(d>=5).sum()]); pm=np.append(stats.poisson.pmf(range(5),3),stats.poisson.sf(4,3))
    print(obs,(pm*365).round(1),stats.chisquare(obs,pm*365))
    x=np.arange(6); plt.bar(x-.2,obs,.4,label="Observed"); plt.bar(x+.2,pm*365,.4,label="Expected"); plt.xticks(x,list("01234")+["5+"]); plt.legend(); save("oe2_poisson")
    n=rng.normal(50,2,1000); m,s=n.mean(),n.std(ddof=1); print("normal",m,s)
    plt.hist(n,30,density=True); g=np.linspace(43,57,200); plt.plot(g,stats.norm.pdf(g,50,2)); save("oe2_normal")
    z=(n-50)/2; print([(abs(z)<=k).mean() for k in (1,2,3)])
    e=stats.norm.ppf(np.linspace(0,1,11),m,s); o=np.histogram(n,e)[0]; chi=((o-100)**2/100).sum(); print(o,"chi",chi,"p",stats.chi2.sf(chi,7))
    X=pd.read_csv(f"{D}/secom.data",sep=r"\s+",header=None); X.columns=[f"Sensor_{i:03d}" for i in range(1,591)]
    y=pd.read_csv(f"{D}/secom_labels.data",sep=r"\s+",header=None)[0]
    print(X.shape,y.value_counts().to_dict(),"missing",X.isna().sum().sum(),X.isna().mean().mean(),"over80",(X.isna().mean()>.8).sum())
    A=X.loc[:,X.isna().mean()<=.8]; A=A.fillna(A.median()); P,F=A[y==-1],A[y==1]
    sp=np.sqrt(((len(F)-1)*F.var()+(len(P)-1)*P.var())/(len(A)-2)); dd=((F.mean()-P.mean())/sp).replace([np.inf,-np.inf],np.nan).dropna()
    top=dd.abs().nlargest(5).index; print(A.shape[1],dd[top].to_dict())
    fig,ax=plt.subplots(1,5,figsize=(13,4))
    for a,c in zip(ax,top): a.boxplot([P[c],F[c]],tick_labels=["Pass","Fail"]); a.set_title(c)
    save("oe2_boxplots"); c=top[0]; print(c,P[c].mean(),F[c].mean(),stats.ttest_ind(P[c],F[c]))

def oe3():
    df=pd.read_csv(f"{D}/ames.txt")
    c=["SalePrice","Gr Liv Area","Overall Qual","Lot Area","Year Built","Garage Area","TotRms AbvGrd"]; a=df[c]
    print(df.shape,a.isna().sum().to_dict()); print(a.describe().T.round(1).to_string())
    for m in ["pearson","spearman"]: print(m,a.corr(method=m).SalePrice.sort_values(ascending=False).round(3).to_dict())
    sns.heatmap(a.corr(),annot=True,fmt=".2f",cmap="coolwarm"); save("oe3_heatmap")
    X=a["Gr Liv Area"].values;Y=a.SalePrice.values; b1,b0=np.polyfit(X,Y,1); ph=b0+b1*X; r=Y-ph; sse=(r**2).sum(); sst=((Y-Y.mean())**2).sum()
    print("b0 b1",b0,b1,"sse sst r2",sse,sst,1-sse/sst,"mse rmse",sse/len(Y),np.sqrt(sse/len(Y)))
    print(pd.DataFrame({"area":X,"price":Y,"pred":ph,"resid":r}).head().round(0).to_string())
    plt.scatter(X,Y,s=6); o=np.argsort(X); plt.plot(X[o],ph[o],"r"); plt.xlabel("Gr Liv Area");plt.ylabel("SalePrice"); save("oe3_regression")
    plt.scatter(ph,r,s=6); plt.axhline(0,c="r"); plt.xlabel("Predicted");plt.ylabel("Residual"); save("oe3_residuals")

def oe4():
    import statsmodels.api as sm
    from sklearn.model_selection import train_test_split
    df=pd.read_csv(f"{D}/student-mat.csv",sep=None,engine="python")
    print(df.shape,df.isna().sum().sum(),df.duplicated().sum()); print(df.G3.describe().to_dict()); print(df.groupby("sex").G3.agg(["count","mean","std","median"]))
    sns.histplot(df.G3,bins=21); save("oe4_hist"); sns.boxplot(df,x="sex",y="G3"); save("oe4_gender")
    f,m=df[df.sex=="F"].G3,df[df.sex=="M"].G3; t=stats.ttest_ind(f,m,equal_var=False); ci=t.confidence_interval()
    sp=np.sqrt(((len(f)-1)*f.var()+(len(m)-1)*m.var())/(len(df)-2)); print("welch",t,f.mean()-m.mean(),(f.mean()-m.mean())/sp,ci)
    t=stats.ttest_rel(df.G3,df.G1); print("paired",(df.G3-df.G1).mean(),t,t.confidence_interval())
    sns.histplot(df.G3-df.G1,discrete=True); plt.axvline(0,c="r"); save("oe4_paired")
    print("one",df.G3.mean(),stats.ttest_1samp(df.G3,12))
    res=np.where(df.G3>=10,"Pass","Fail")
    for med in [df.Medu, df.Medu.replace({0:1})]:
        ct=pd.crosstab(med,res); c=stats.chi2_contingency(ct,correction=False); print(ct,c.statistic,c.pvalue,c.dof,c.expected_freq.round(2))
    for col in ["absences","studytime"]:
        print(col,stats.pearsonr(df[col],df.G3),stats.spearmanr(df[col],df.G3))
    plt.scatter(df.absences,df.G3,s=10);plt.xlabel("absences");plt.ylabel("G3");save("oe4_absences")
    print(df.studytime.value_counts().sort_index().to_dict()); sns.boxplot(df,x="studytime",y="G3");save("oe4_studytime")
    l=LinearRegression().fit(df[["studytime"]],df.G3); p=l.predict(df[["studytime"]]); print("simple",l.intercept_,l.coef_,r2_score(df.G3,p),mean_squared_error(df.G3,p),mean_squared_error(df.G3,p)**.5)
    plt.scatter(df.studytime,df.G3,s=10); o=np.argsort(df.studytime.values); plt.plot(df.studytime.values[o],p[o],"r");save("oe4_simplereg")
    cols=["studytime","absences","failures","Medu","Fedu"]; a,b,y,t=train_test_split(df[cols],df.G3,test_size=.2,random_state=42)
    l=LinearRegression().fit(a,y); print("multi",l.intercept_,dict(zip(cols,l.coef_)))
    for X,Y in [(a,y),(b,t)]: e=mean_squared_error(Y,l.predict(X)); print(r2_score(Y,l.predict(X)),e,e**.5)
    o=sm.OLS(y,sm.add_constant(a)).fit(); print(o.summary())
    r=o.resid; fig,ax=plt.subplots(1,3,figsize=(13,4)); ax[0].scatter(o.fittedvalues,r,s=8); ax[0].axhline(0,c="r"); ax[1].hist(r,25); stats.probplot(r,plot=ax[2]); save("oe4_diagnostics")

def oe5():
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.stats.diagnostic import acorr_ljungbox
    d=pd.read_csv(f"{D}/INFY.csv",skiprows=3,names=["Date","Close","High","Low","Open","Volume"],parse_dates=["Date"],index_col="Date").sort_index()
    d=d[d.index>d.index.max()-pd.DateOffset(years=3)]; c=d.Close
    print(d.shape,d.index.min(),d.index.max(),d.isna().sum().sum(),d.index.duplicated().sum())
    c.plot(title="INFY close");save("oe5_close")
    s=c.pct_change().dropna(); l=np.log(c/c.shift()).dropna(); print(s.describe().to_dict(),l.describe().to_dict(),"skew kurt",l.skew(),l.kurt(),stats.shapiro(l),stats.normaltest(l))
    plt.hist(l,50,density=True); g=np.linspace(l.min(),l.max(),200); plt.plot(g,stats.norm.pdf(g,l.mean(),l.std()));save("oe5_returns")
    for m in ["additive","multiplicative"]:
        r=seasonal_decompose(c,model=m,period=21); r.plot();save(f"oe5_{m}"); print(m,r.seasonal.min(),r.seasonal.max())
    c.plot(label="Close");c.rolling(30).mean().plot(label="MA30");c.rolling(90).mean().plot(label="MA90");plt.legend();save("oe5_ma")
    n=int(len(c)*.8); tr,te=c[:n],c[n:]; print(len(tr),len(te),te.index[0])
    for x in [tr,tr.diff().dropna()]: a=adfuller(x); print("adf",a[0],a[1],a[4])
    fig,ax=plt.subplots(1,2,figsize=(11,4)); plot_acf(tr.diff().dropna(),ax=ax[0],lags=30);plot_pacf(tr.diff().dropna(),ax=ax[1],lags=30);save("oe5_acf")
    v=tr.values; fits={o:ARIMA(v,order=o).fit() for o in [(0,1,0),(1,1,1)]}
    for o,f in fits.items(): print(o,f.aic,f.bic)
    r=fits[(0,1,0)].resid[1:]; plt.subplot(121);plt.plot(r);plt.subplot(122);plt.hist(r,40);save("oe5_resid")
    print(acorr_ljungbox(r,lags=[10,20]))
    fc={"ARIMA(0,1,0)":fits[(0,1,0)].forecast(len(te)),"SMA-30":np.repeat(v[-30:].mean(),len(te)),"Holt":ExponentialSmoothing(v,trend="add").fit().forecast(len(te))}
    plt.plot(tr,label="Train");plt.plot(te,label="Actual")
    for k,f in fc.items(): e=te.values-f; print(k,abs(e).mean(),np.sqrt((e**2).mean()),(abs(e)/te.values).mean()*100); plt.plot(te.index,f,label=k)
    plt.legend();save("oe5_forecasts")
    f=ARIMA(c.values,order=(0,1,0)).fit().get_forecast(30); ci=f.conf_int(); idx=pd.bdate_range(c.index[-1],periods=31)[1:]
    print("fc",f.predicted_mean[0],ci[0],ci[-1]); plt.plot(c[-120:]);plt.plot(idx,f.predicted_mean);plt.fill_between(idx,ci[:,0],ci[:,1],alpha=.3);save("oe5_30day")

def oe6():
    raw=pd.read_csv(f"{D}/covid.csv",parse_dates=["date"]); print(raw.shape,raw.date.min(),raw.date.max())
    df=raw[raw.location=="India"].sort_values("date")[["date","new_cases","total_cases","new_deaths","total_deaths"]]
    print(df.shape,df.date.min(),df.date.max(),df.isna().sum().to_dict(),df.date.duplicated().sum())
    print(df[["new_cases","new_deaths"]].describe().to_string())
    print((df.new_cases==0).mean(), df.loc[df.new_cases.idxmax(),["date","new_cases"]].tolist(), df.total_cases.max(),df.total_deaths.max())
    df.plot(x="date",y="total_cases");save("oe6_total"); df.plot(x="date",y="new_cases");save("oe6_daily")
    ma=df.new_cases.rolling(7).mean(); print("ma peak",ma.max(),df.date.loc[ma.idxmax()])
    plt.plot(df.date,df.new_cases,alpha=.4,label="Daily");plt.plot(df.date,ma,label="7-day MA");plt.legend();save("oe6_ma")
    p=df.dropna(subset=["new_cases","new_deaths"]); X=p[["new_cases"]];y=p.new_deaths; m=LinearRegression().fit(X,y); h=m.predict(X)
    print(len(p),p.new_cases.corr(y),m.intercept_,m.coef_,r2_score(y,h),mean_squared_error(y,h)**.5)
    plt.scatter(X,y,s=6);plt.plot(X,h,"r");plt.xlabel("new_cases");plt.ylabel("new_deaths");save("oe6_regression")

for f in [oe1,oe2,oe3,oe4,oe5,oe6]: print("=====",f.__name__); f()
