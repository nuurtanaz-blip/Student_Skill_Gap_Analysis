from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from preprocessing import engineer, tokens, TEXT, TARGET, COUNTS, ProfileEncoder

OUT = Path(__file__).resolve().parent / 'charts'
def save(name):
    plt.tight_layout(); plt.savefig(OUT / (name+'.png'), dpi=160); plt.close()
def generate(df):
    df = engineer(df); OUT.mkdir(exist_ok=True)
    plt.figure(figsize=(9,5)); df[TARGET].value_counts().plot.bar(); plt.title('Career aspiration distribution'); save('01_roles')
    for i,col in enumerate(TEXT,2):
        counts = Counter(t for v in df[col] for t in tokens(v))
        plt.figure(figsize=(9,5)); pairs=counts.most_common(12)[::-1]; plt.barh([p[0] for p in pairs],[p[1] for p in pairs]); plt.title(col.replace('_',' ').title()); save(f'0{i}_{col}')
    for i,col in enumerate(['rating','rating.1'],5):
        plt.figure(figsize=(8,4)); df[col].value_counts().sort_index().plot.bar(); plt.title(col+' distribution'); save(f'0{i}_rating')
    plt.figure(figsize=(11,8)); sns.heatmap(ProfileEncoder().fit_transform(df).corr(), cmap='coolwarm', center=0); plt.title('Encoded feature correlation (exploratory)'); save('07_correlation')
    plt.figure(figsize=(8,5)); df[COUNTS].plot.hist(alpha=.45, ax=plt.gca()); plt.title('Skill count distributions'); save('08_counts')
