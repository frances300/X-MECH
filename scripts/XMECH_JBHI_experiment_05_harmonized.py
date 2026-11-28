from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score
B=Path.cwd(); d=pd.read_csv(B/'XMECH_9658_window_features.csv'); d=d[d.subject.between(1,8)]
features=[c for c in d if c not in ['subject','activity_id']]; classes=np.sort(d.activity_id.unique())
rows=[]
for s in range(1,9):
 tr=d[d.subject!=s]; te=d[d.subject==s]; model=make_pipeline(StandardScaler(),SVC(C=1.,kernel='rbf',gamma='scale',cache_size=1000)); model.fit(tr[features],tr.activity_id); p=model.predict(te[features]); y=te.activity_id.to_numpy(); present=np.unique(y)
 # Correct all-class metrics: all predictions count as errors, absent test classes get 0 for F1
 rows.append(dict(subject=s,n_test=len(te),n_classes_present=len(present),predicted_absent_class_count=int(np.sum(~np.isin(p,present))),accuracy=accuracy_score(y,p),macro_f1_all12=f1_score(y,p,labels=classes,average='macro',zero_division=0),macro_f1_present=f1_score(y,p,labels=present,average='macro',zero_division=0),balanced_accuracy_present=recall_score(y,p,labels=present,average='macro',zero_division=0),balanced_accuracy_all12=recall_score(y,p,labels=classes,average='macro',zero_division=0)))
 print('Completed subject',s,flush=True)
out=pd.DataFrame(rows); out.to_csv(B/'XMECH_JBHI_experiment_05_harmonized_svm.csv',index=False)
rf=pd.read_csv(B/'XMECH_Reviewer3_full26_LOSO.csv'); comparison=out[['subject','accuracy','macro_f1_present','balanced_accuracy_present']].merge(rf,on='subject',suffixes=('_svm','_rf')); comparison.to_csv(B/'XMECH_JBHI_experiment_05_comparison.csv',index=False)
with open(B/'XMECH_JBHI_experiment_05_report.md','w') as f:
 f.write('# Experiment 5 — Harmonized SVM evaluation\n\n')
 f.write('Eight fixed LOSO splits; RBF SVM with C=1, gamma=scale; standardization fitted on seven training subjects only.\n\n')
 f.write('**Metric policy:** Accuracy always counts every held-out observation. Macro-F1 and balanced accuracy are averaged over the activity classes *present in each held-out subject*, with undefined per-class precision/F1 set to zero. Also provide all-12-class macro-F1 for transparency.\n\n')
 f.write('The original R script defines test-fold factor levels and computes macro-F1 and balanced accuracy over classes present in the test fold. However, it constructs a predicted factor with those test-only levels, which can drop predictions of absent test classes from the confusion-matrix denominator. Thus original R RF macro-F1 and balanced accuracy may not be exactly comparable to correctly counted SVM metrics; RF must be rerun from predictions for a fully harmonized comparison.\n\n')
 f.write(out.to_markdown(index=False,floatfmt='.4f')+'\n\n')
 f.write('## SVM eight-fold mean ± sample SD\n\n')
 for c in ['accuracy','macro_f1_present','balanced_accuracy_present','macro_f1_all12','balanced_accuracy_all12']:
  f.write(f'- {c}: {out[c].mean()*100:.2f} ± {out[c].std(ddof=1)*100:.2f}%\n')
 f.write('\n**Important:** RF values in the comparison CSV are preserved published-study results, not recomputed under this policy. They should not be treated as a rigorously harmonized classifier comparison until RF fold predictions are recovered or RF is rerun.\n')
print(out.to_string(index=False));print('mean',out.select_dtypes('number').mean().to_dict())
