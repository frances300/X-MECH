"""New sklearn RF 500-tree LOSO benchmark; NOT bitwise R randomForest replication."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
B=Path.cwd()
df=pd.read_csv(B/'XMECH_9658_window_features.csv'); df=df[df.subject.between(1,8)]
features=[c for c in df if c not in ('subject','activity_id')]
labels=sorted(df.activity_id.unique()); assert len(df)==9627 and len(features)==26 and len(labels)==12
rows=[]
for s in range(1,9):
 tr=df[df.subject!=s];te=df[df.subject==s]
 model=RandomForestClassifier(n_estimators=500,max_features=5,random_state=1000+s,n_jobs=-1)
 model.fit(tr[features],tr.activity_id)
 y=te.activity_id.to_numpy(); pred=model.predict(te[features]); present=sorted(np.unique(y))
 cm=confusion_matrix(y,pred,labels=labels)
 recalls=np.divide(np.diag(cm),cm.sum(axis=1),out=np.zeros(len(labels)),where=cm.sum(axis=1)!=0)
 out={'subject':s,'n_test':len(te),'n_classes_present':len(present),'predicted_absent_class_count':int((~np.isin(pred,present)).sum()),
 'accuracy':accuracy_score(y,pred),'macro_f1_present':f1_score(y,pred,labels=present,average='macro',zero_division=0),
 'balanced_accuracy_present':float(np.mean([recalls[labels.index(v)] for v in present])),
 'macro_f1_all12':f1_score(y,pred,labels=labels,average='macro',zero_division=0),
 'balanced_accuracy_all12':float(recalls.mean())}
 rows.append(out);print('fold',s,'accuracy',round(out['accuracy']*100,2),flush=True)
res=pd.DataFrame(rows);res.to_csv(B/'XMECH_JBHI_experiment_06_rf500_folds.csv',index=False)
svm=pd.read_csv(B/'XMECH_JBHI_experiment_05_harmonized_svm.csv')
metrics=['accuracy','macro_f1_present','balanced_accuracy_present','macro_f1_all12','balanced_accuracy_all12']
summary=[]
for name,data in [('RF sklearn 500-tree mtry5',res),('SVM RBF C1 scaled',svm)]:
 summary.append({'model':name,**{f'{m}_mean_pct':100*data[m].mean() for m in metrics},**{f'{m}_sd_pct':100*data[m].std(ddof=1) for m in metrics}})
pd.DataFrame(summary).to_csv(B/'XMECH_JBHI_experiment_06_rf_svm_summary.csv',index=False)
from scipy.stats import wilcoxon
report=['# Experiment 6: Corrected metric policy and 500-tree RF comparison','', 'A new scikit-learn Random Forest (500 trees, max_features=5, seed 1000+held-out subject) was trained on each of eight subject-independent folds. This is a **new Python implementation**, not an exact replication of R randomForest; tree algorithms and random generators differ. The same dataset and held-out participants were used as for the fixed-hyperparameter RBF SVM. No nested tuning was performed.','', 'Every prediction is counted in accuracy. Per-subject macro-F1 and balanced accuracy average classes present in the true test labels; predictions of absent classes are counted as errors. All-12 macro-F1 is also reported.','',pd.DataFrame(summary).round(3).to_markdown(index=False),'','## Subject-level RF metrics','',res.round(4).to_markdown(index=False),'','## Paired comparisons (exploratory; eight subjects)','']
for m in metrics[:3]:
 dif=res[m].to_numpy()-svm.sort_values('subject')[m].to_numpy()
 p=wilcoxon(dif,zero_method='wilcox',alternative='two-sided',method='auto').pvalue
 report.append(f'- {m}: mean paired RF minus SVM = {100*dif.mean():.2f} percentage points; Wilcoxon two-sided p={p:.4f}.')
report+=['','## Caveats','- This analysis does not reproduce the original R implementation exactly; do not replace the published 82.42% value with the Python result without explicitly identifying the new implementation.','- Some test subjects have fewer than 12 observed activities; all-12 macro metrics answer a different question.','- The dataset was segmented using known activity-run boundaries and interpolation that may use future observations; no live deployment validation.','- The eight subjects are the units of paired comparison; avoid treating windows as independent replicates.']
(B/'XMECH_JBHI_experiment_06_report.md').write_text('\n'.join(report))
print(pd.DataFrame(summary).round(3).to_string(index=False))
