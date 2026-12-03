from pathlib import Path
import json, joblib, pandas as pd
from flask import Flask, render_template, request, send_from_directory
from preprocessing import CAT, TEXT
from skill_gap import analyze
ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
def artifact():
    path=ROOT/'models/model.joblib'
    return joblib.load(path) if path.exists() else None
@app.route('/')
def home(): return render_template('index.html',ready=artifact() is not None)
@app.route('/predict',methods=['GET','POST'])
def predict():
    a=artifact()
    if not a: return render_template('index.html',ready=False),503
    if request.method=='GET': return render_template('predict.html',options=a['options'],fields=TEXT,roles=a['labels'].classes_)
    profile={c:request.form.get(c,'').strip() for c in CAT+TEXT}
    if any(profile[c] not in a['options'][c] for c in CAT): return 'Invalid profile selection',400
    probs=a['model'].predict_proba(pd.DataFrame([profile]))[0]; idx=int(probs.argmax()); role=a['labels'].inverse_transform([a['model'].classes_[idx]])[0]
    target=request.form.get('target') or role
    if target not in a['profiles']: return 'Invalid target role',400
    gaps,score=analyze(profile,a['profiles'][target])
    return render_template('result.html',role=role,target=target,confidence=round(float(probs[idx])*100,1),gaps=gaps,score=score,model=a['name'])
@app.route('/dashboard')
def dashboard():
    p=ROOT/'models/metrics.json'; metrics=json.loads(p.read_text()) if p.exists() else {}
    return render_template('dashboard.html',metrics=metrics,charts=sorted(x.name for x in (ROOT/'charts').glob('*.png')))
@app.route('/charts/<path:name>')
def chart(name): return send_from_directory(ROOT/'charts',name)
if __name__=='__main__': app.run(debug=False)
