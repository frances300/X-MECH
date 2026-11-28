"""Grouped held-out-subject permutation importance for X-MECH. Run in same folder as CSV.
Diagnostic sklearn 200-tree RF; NOT interchangeable with original R 500-tree RF.
Group values permuted jointly by window to retain within-group dependence.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import wilcoxon
ROOT=Path.cwd()
D=pd.read_csv(ROOT/'XMECH_9658_window_features.csv')
D=D[D.subject.between(1,8)].copy()
features=[c for c in D if c not in ('subject','activity_id')]
X=D[features].to_numpy(); y=D.activity_id.to_numpy(); subjects=D.subject.to_numpy()
groups={
 'Hand acceleration':[c for c in features if c.startswith('hand_acc_')],
 'Chest acceleration':[c for c in features if c.startswith('chest_acc_')],
 'Ankle acceleration':[c for c in features if c.startswith('ankle_acc_')],
 'Heart rate':[c for c in features if c.startswith('heart_rate_')],
 'Temperature':[c for c in features if '_temp_' in c],
}
assert set(sum(groups.values(),[]))==set(features)
rows=[]; folds=[]
for subject in range(1,9):
 tr=subjects!=subject; te=~tr
 model=RandomForestClassifier(n_estimators=200,max_features=5,random_state=1000+subject,n_jobs=-1)
 model.fit(X[tr],y[tr]); test=X[te].copy(); truth=y[te]
 baseline=accuracy_score(truth,model.predict(test))
 folds.append({'subject':subject,'n_test':len(truth),'baseline_accuracy_pct':100*baseline})
 for gi,(group,cols) in enumerate(groups.items()):
  ix=[features.index(c) for c in cols]
  for repeat in range(5):
   rng=np.random.default_rng(20261024+subject*100+gi*10+repeat)
   perm=test.copy(); perm[:,ix]=test[rng.permutation(len(test))][:,ix]
   shuffled=accuracy_score(truth,model.predict(perm))
   rows.append({'subject':subject,'group':group,'n_features':len(cols),'repeat':repeat+1,'baseline_accuracy_pct':100*baseline,'permuted_accuracy_pct':100*shuffled,'accuracy_drop_pp':100*(baseline-shuffled)})
 print('Completed subject',subject,flush=True)
raw=pd.DataFrame(rows); raw.to_csv(ROOT/'XMECH_JBHI_experiment_03_grouped_permutations.csv',index=False)
fold_group=raw.groupby(['subject','group','n_features'],as_index=False).agg(mean_drop_pp=('accuracy_drop_pp','mean'),sd_repeat_pp=('accuracy_drop_pp','std'))
fold_group.to_csv(ROOT/'XMECH_JBHI_experiment_03_grouped_by_subject.csv',index=False)
summary=fold_group.groupby(['group','n_features'],as_index=False).agg(mean_drop_pp=('mean_drop_pp','mean'),sd_between_subjects_pp=('mean_drop_pp','std'),positive_subjects=('mean_drop_pp',lambda x:int((x>0).sum())))
summary=summary.sort_values('mean_drop_pp',ascending=False)
summary.to_csv(ROOT/'XMECH_JBHI_experiment_03_grouped_summary.csv',index=False)
pd.DataFrame(folds).to_csv(ROOT/'XMECH_JBHI_experiment_03_baseline_folds.csv',index=False)
print(summary.to_string(index=False));print('Mean diagnostic accuracy:',pd.DataFrame(folds).baseline_accuracy_pct.mean())
