from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent
w=pd.read_csv(r/'reference_results/XMECH_JBHI_experiment_12_rf500_ablation_verified.csv').pivot(index='subject',columns='configuration',values='accuracy')*100
ax=w[['full26','acc18','acc_hr20','acc_temp24']].plot(marker='o',figsize=(8,4.5)); ax.set(xlabel='Held-out participant',ylabel='Accuracy (%)',xticks=range(1,9)); ax.legend(['Full 26','Acceleration 18','Acceleration + HR 20','Acceleration + temperature 24']); ax.figure.tight_layout(); (r/'work').mkdir(exist_ok=True); ax.figure.savefig(r/'work/subject_ablation.png',dpi=300)
