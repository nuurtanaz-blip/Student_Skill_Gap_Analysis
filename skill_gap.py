from collections import Counter
from preprocessing import TEXT, tokens

def build_profiles(X, y):
    profiles = {}
    for role in sorted(set(y)):
        group = X.loc[y == role]
        profiles[role] = {}
        for col in TEXT:
            counts = Counter(t for v in group[col].fillna('') for t in tokens(v))
            profiles[role][col] = sorted(t for t,n in counts.items() if n / len(group) >= .4)
    return profiles

def analyze(profile, expected):
    result = []
    for col in TEXT:
        have = tokens(profile.get(col,'')); need = set(expected[col])
        result.append(dict(category=col.replace('_',' ').title(), existing=sorted(have & need), missing=sorted(need-have), total=len(need)))
    total = sum(r['total'] for r in result)
    score = round(100 * sum(len(r['existing']) for r in result)/total) if total else None
    return result, score
