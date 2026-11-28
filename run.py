"""Reproduce feature-table experiments; archived results are never overwritten."""
from pathlib import Path
import argparse, subprocess, sys, shutil
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
R=Path(__file__).resolve().parent; REF=R/'reference_results'; W=R/'work'; W.mkdir(exist_ok=True)
DATA=R/'data'/'XMECH_9658_window_features.csv'
A='XMECH_JBHI_experiment_12_rf500_ablation_verified.csv'; F='XMECH_JBHI_experiment_06_rf500_folds.csv'; S='XMECH_JBHI_experiment_05_harmonized_svm.csv'
M=['accuracy','macro_f1_present','balanced_accuracy_present']
def audit():
 a=pd.read_csv(REF/A); f=pd.read_csv(REF/F).set_index('subject').sort_index(); s=pd.read_csv(REF/S).set_index('subject').sort_index()
 assert len(a)==32 and not a.duplicated(['subject','configuration']).any()
 assert set(a.configuration)=={'full26','acc18','acc_hr20','acc_temp24'}
 assert all(set(g.subject)==set(range(1,9)) for _,g in a.groupby('configuration'))
 assert list(f.index)==list(s.index)==list(range(1,9))
 assert np.allclose(a[a.configuration=='full26'].set_index('subject').sort_index()[M],f[M])
 rows=[]
 for name,g in [('RF500',f),('SVM',s)]:
  for m in M+['macro_f1_all12','balanced_accuracy_all12']: rows.append(dict(model=name,metric=m,mean_pct=g[m].mean()*100,sd_pct=g[m].std()*100))
 pd.DataFrame(rows).to_csv(W/'classifier_summary.csv',index=False)
 w=a.pivot(index='subject',columns='configuration',values='accuracy'); rows=[]
 for name,g in a.groupby('configuration'):
  d=w[name]-w.full26; rows.append(dict(configuration=name,**{m+'_pct':100*g[m].mean() for m in M},delta_pp=100*d.mean(),p=wilcoxon(d).pvalue if name!='full26' else np.nan))
 pd.DataFrame(rows).to_csv(W/'ablation_summary.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False)); print('RF vs SVM accuracy p:',wilcoxon(f.accuracy-s.accuracy).pvalue)
 print('Rank stability:',pd.read_csv(REF/'XMECH_JBHI_experiment_02_rank_stability.csv').spearman_rank_rho.mean())
 print(pd.read_csv(REF/'XMECH_JBHI_experiment_03_grouped_summary.csv').to_string(index=False))
 print('Archived numerical consistency checks passed; no model training performed by audit.')
def load():
 d=pd.read_csv(DATA); assert d.shape==(9658,28); d=d[d.subject.between(1,8)].copy(); assert len(d)==9627 and d.activity_id.nunique()==12
 cols=[c for c in d if c not in ['subject','activity_id']]; assert np.isfinite(d[cols]).all().all(); return d,cols
def train(subject,kind,jobs):
 d,cols=load(); tr=d[d.subject!=subject]; te=d[d.subject==subject]; assert not set(tr.subject)&set(te.subject)
 groups={'full26':cols,'acc18':[c for c in cols if '_acc_' in c],'acc_hr20':[c for c in cols if '_acc_' in c or c.startswith('heart_rate_')],'acc_temp24':[c for c in cols if '_acc_' in c or '_temp_' in c]}; assert list(map(len,groups.values()))==[26,18,20,24]
 names=list(groups) if kind=='ablation' else ['svm'] if kind=='svm' else ['full26']; y=te.activity_id.to_numpy(); present=np.unique(y); labels=np.unique(d.activity_id)
 for name in names:
  path=W/f'{name}_subject{subject}.csv'; features=cols if name=='svm' else groups[name]
  model=make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',gamma='scale',cache_size=1000)) if name=='svm' else RandomForestClassifier(n_estimators=500,max_features=5,random_state=1000+subject,n_jobs=jobs)
  model.fit(tr[features].to_numpy(),tr.activity_id.to_numpy()); p=model.predict(te[features].to_numpy()); row=dict(subject=subject,configuration=name,n_test=len(y),accuracy=accuracy_score(y,p),macro_f1_present=f1_score(y,p,labels=present,average='macro',zero_division=0),balanced_accuracy_present=recall_score(y,p,labels=present,average='macro',zero_division=0),macro_f1_all12=f1_score(y,p,labels=labels,average='macro',zero_division=0),balanced_accuracy_all12=recall_score(y,p,labels=labels,average='macro',zero_division=0)); pd.DataFrame([row]).to_csv(path,index=False); pd.DataFrame({'row_index':te.index,'actual':y,'predicted':p}).to_csv(W/f'{name}_subject{subject}_predictions.csv',index=False)
  ref=pd.read_csv(REF/(S if name=='svm' else A)); ref=ref[ref.subject==subject]; ref=ref[ref.configuration==name] if name!='svm' else ref; delta=np.max(np.abs(ref[M].iloc[0].to_numpy()-np.array([row[m] for m in M]))); print(name,subject,'max metric difference:',delta,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('action',choices=['audit','train','explain','coverage']); p.add_argument('--subject',type=int,choices=range(1,9)); p.add_argument('--models',choices=['rf','svm','ablation'],default='ablation'); p.add_argument('--jobs',type=int,default=2); a=p.parse_args()
 if a.action=='audit': audit()
 elif a.action=='train':
  for s in ([a.subject] if a.subject else range(1,9)): train(s,a.models,a.jobs)
 else:
  shutil.copy2(DATA,W/DATA.name)
  for n in (['02','03'] if a.action=='explain' else ['04_audit']): subprocess.run([sys.executable,str(R/'scripts'/f'XMECH_JBHI_experiment_{n}.py')],cwd=W,check=True)
