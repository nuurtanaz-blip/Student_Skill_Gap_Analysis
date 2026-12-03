# SkillBridge AI
Windows VS Code instructions:
1. Extract ZIP and open the Student_Skill_Gap_Analysis folder in VS Code.
2. Use Python 3.10–3.12. Open Terminal > New Terminal.
3. Run `python -m venv venv`.
4. Run `.\venv\Scripts\python.exe -m pip install -r requirements.txt`.
5. Place the ORIGINAL internship CSV in dataset/student_data.csv.
6. Run `.\venv\Scripts\python.exe train_model.py`.
7. Run `.\venv\Scripts\python.exe app.py` and open http://127.0.0.1:5000.
8. Visit Assessment and Analytics; capture screenshots for the report.
The best model is selected by training-only cross-validation, not by test-set tuning. Test accuracy is not guaranteed. Five-fold training CV requires at least five training examples per class. Encoders and scaler are fitted inside each CV fold. Unseen categories encode as -1; the website restricts categorical selections to training values. Raw skill text is retained for future NLP but only counts are used for prediction. Recommendations use training-only role profiles, not professional standards. No original dataset or real results were supplied. Do not submit before training and verifying all requirements.
