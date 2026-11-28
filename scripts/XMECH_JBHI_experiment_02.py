"""X-MECH experiment 02: held-out-subject permutation importance and feature correlation.
Run: python XMECH_JBHI_experiment_02.py
Uses 200-tree RF for computationally efficient diagnostic, not the original 500-tree RF.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import spearmanr
from pathlib import Path
ROOT=Path.cwd()
D=pd.read_csv(ROOT/'XMECH_9658_window_features.csv')
D=D[D.subject.between(1,8)].copy()
features=[c for c in D if c not in ('subject','activity_id')]
X=D[features].to_numpy(); y=D.activity_id.to_numpy(); groups=D.subject.to_numpy()
rows=[]; fold_summary=[]
for subject in range(1,9):
    tr=groups!=subject; te=~tr
    model=RandomForestClassifier(n_estimators=200,max_features=5,random_state=1000+subject,n_jobs=-1)
    model.fit(X[tr],y[tr]); test=X[te].copy(); truth=y[te]
    baseline=accuracy_score(truth,model.predict(test))
    rng=np.random.default_rng(20261024+subject)
    for j,feature in enumerate(features):
        perm=test.copy(); perm[:,j]=perm[rng.permutation(len(perm)),j]
        perm_accuracy=accuracy_score(truth,model.predict(perm))
        rows.append({'subject':subject,'feature':feature,'baseline_accuracy':baseline,'permuted_accuracy':perm_accuracy,'accuracy_drop_pp':100*(baseline-perm_accuracy)})
    fold_summary.append({'subject':subject,'n_test':int(te.sum()),'rf200_accuracy':baseline})
    print('completed subject',subject,flush=True)
imp=pd.DataFrame(rows)
imp.to_csv(ROOT/'XMECH_JBHI_experiment_02_importance_by_subject.csv',index=False)
pivot=imp.pivot(index='feature',columns='subject',values='accuracy_drop_pp')
summary=imp.groupby('feature').agg(mean_drop_pp=('accuracy_drop_pp','mean'),sd_drop_pp=('accuracy_drop_pp','std'),positive_folds=('accuracy_drop_pp',lambda x:int((x>0).sum()))).reset_index().sort_values('mean_drop_pp',ascending=False)
rank=pivot.rank(axis=0,ascending=False)
summary['top5_folds']=summary.feature.map((rank<=5).sum(axis=1).to_dict())
summary.to_csv(ROOT/'XMECH_JBHI_experiment_02_importance_summary.csv',index=False)
rank_corr=[]
for a in range(1,9):
    for b in range(a+1,9):
        rank_corr.append({'subject_a':a,'subject_b':b,'spearman_rank_rho':spearmanr(rank[a],rank[b]).statistic})
pd.DataFrame(rank_corr).to_csv(ROOT/'XMECH_JBHI_experiment_02_rank_stability.csv',index=False)
cor=D[features].corr(method='spearman').abs()
pairs=[]
for i,a in enumerate(features):
    for b in features[i+1:]:
        pairs.append({'feature_a':a,'feature_b':b,'abs_spearman_rho':cor.loc[a,b]})
pd.DataFrame(pairs).sort_values('abs_spearman_rho',ascending=False).to_csv(ROOT/'XMECH_JBHI_experiment_02_feature_correlations.csv',index=False)
pd.DataFrame(fold_summary).to_csv(ROOT/'XMECH_JBHI_experiment_02_rf200_folds.csv',index=False)
print('TOP FEATURES\n',summary.head(10).to_string(index=False))
print('Mean pairwise rank Spearman:',np.mean([r['spearman_rank_rho'] for r in rank_corr]))
print('RF200 mean accuracy:',np.mean([f['rf200_accuracy'] for f in fold_summary]))
