import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder

TEXT = ['technical_skills','programming_languages','soft_skills']
CAT = ['year','current_course','rating','rating.1','projects','challenges_faced','career_support_needed','preferred_learning_method']
TARGET = 'job_role_aspiration'
COUNTS = ['skill_count','lang_count','soft_skills_count']

def tokens(value):
    return {s.strip().lower() for s in str(value).split(',') if s.strip()}

def engineer(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_', regex=False)
    for col, count in zip(TEXT, COUNTS):
        df[col] = df[col].fillna('').astype(str)
        df[count] = df[col].map(lambda x: len([s for s in x.split(',') if s.strip()]))
    df['skills_text'] = df[TEXT[0]]
    df['langs_text'] = df[TEXT[1]]
    for col in CAT:
        df[col] = df[col].fillna('Unknown').astype(str).str.strip()
    return df

class ProfileEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = engineer(X)
        self.encoders_ = {c: LabelEncoder().fit(X[c]) for c in CAT}
        return self
    def transform(self, X):
        X = engineer(X)
        for c, enc in self.encoders_.items():
            mapping = dict(zip(enc.classes_, range(len(enc.classes_))))
            X[c] = X[c].map(mapping).fillna(-1)
        return X[CAT + COUNTS].astype(float)
    def get_feature_names_out(self, input_features=None):
        return CAT + COUNTS
