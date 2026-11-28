"""Reproducible audit of X-MECH feature-table class coverage and source-code preprocessing assumptions."""
from pathlib import Path
import pandas as pd
ROOT=Path.cwd()
D=pd.read_csv(ROOT/'XMECH_9658_window_features.csv')
assert len(D)==9658 and len(D.columns)==28
counts=pd.crosstab(D['subject'],D['activity_id'])
counts.to_csv(ROOT/'XMECH_JBHI_experiment_04_subject_activity_counts.csv')
rows=[]
for subject, sub in D.groupby('subject'):
    rows.append({'subject':int(subject),'windows':len(sub),'classes_present':sub.activity_id.nunique(),
                 'classes_missing_of_12':12-sub.activity_id.nunique(),
                 'largest_class_fraction_pct':round(100*sub.activity_id.value_counts(normalize=True).iloc[0],2)})
summary=pd.DataFrame(rows)
summary.to_csv(ROOT/'XMECH_JBHI_experiment_04_subject_coverage.csv',index=False)
print(summary.to_string(index=False))
print('\nOverall activity IDs:',sorted(D.activity_id.unique().tolist()))
print('Primary analysis subjects 1-8:',len(D[D.subject.between(1,8)]))
print('Missing feature cells:',int(D.iloc[:,2:].isna().sum().sum()))
