
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from preprocessing import engineer, ProfileEncoder, TARGET, CAT, TEXT, COUNTS
from skill_gap import build_profiles
from eda import generate, save, plt

ROOT = Path(__file__).resolve().parent


def main():

    # 1. Load dataset
    dataset_path = ROOT / "dataset" / "student_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError("student_data.csv not found")

    df = engineer(pd.read_csv(dataset_path))

    if df[TARGET].isna().any():
        raise ValueError("Missing career labels")

    df[TARGET] = df[TARGET].astype(str).str.strip()

    num_classes = df[TARGET].nunique()

    print("\nDataset loaded successfully")
    print("Number of records:", len(df))
    print("Number of career classes:", num_classes)
    print("\nCareer distribution:")
    print(df[TARGET].value_counts())

    if len(df) != 45 or num_classes != 5:
        print(
            "\nWarning: Alternative dataset is being used."
            " Original requirement: 45 records and 5 classes."
        )

    # 2. Generate EDA charts
    ROOT.joinpath("charts").mkdir(exist_ok=True)
    ROOT.joinpath("models").mkdir(exist_ok=True)

    print("\nGenerating EDA charts...")
    generate(df)

    # 3. Prepare features and target
    X = df[TEXT + CAT]

    labels = LabelEncoder()
    y = labels.fit_transform(df[TARGET])

    class_ids = np.arange(len(labels.classes_))

    # 4. Stratified train-test split
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    print("\nTraining records:", len(Xtr))
    print("Testing records:", len(Xte))

    if set(yte) != set(class_ids) or set(ytr) != set(class_ids):
        raise ValueError(
            "Split does not contain all career classes"
        )

    if min(np.bincount(ytr)) < 5:
        raise ValueError(
            "Insufficient records for stratified 5-fold CV"
        )

    # 5. Cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 6. Define machine learning models
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            multi_class="multinomial",
            solver="lbfgs",
            random_state=42
        )
    }

    metrics = {}
    fitted = {}

    # 7. Train and evaluate both models
    for name, estimator in models.items():

        print("\nTraining", name, "...")

        pipe = Pipeline([
            ("encode", ProfileEncoder()),
            ("scale", StandardScaler()),
            ("model", estimator)
        ])

        scores = cross_val_score(
            pipe,
            Xtr,
            ytr,
            cv=cv,
            scoring="accuracy",
            error_score="raise"
        )

        pipe.fit(Xtr, ytr)

        pred = pipe.predict(Xte)

        p, r, f, _ = precision_recall_fscore_support(
            yte,
            pred,
            average="weighted",
            zero_division=0
        )

        metrics[name] = {
            "accuracy": float(accuracy_score(yte, pred)),
            "train_accuracy": float(pipe.score(Xtr, ytr)),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std())
        }

        fitted[name] = pipe

        slug = name.lower().replace(" ", "_")

        print(
            name,
            "Accuracy:",
            round(metrics[name]["accuracy"] * 100, 2),
            "%"
        )

        # 8. Confusion matrix
        fig, ax = plt.subplots(figsize=(10, 8))

        ConfusionMatrixDisplay.from_predictions(
            yte,
            pred,
            labels=class_ids,
            display_labels=labels.classes_,
            xticks_rotation=35,
            cmap="Blues",
            ax=ax
        )

        plt.title(name + " Confusion Matrix")
        plt.tight_layout()

        save(slug + "_confusion")

        # 9. Multiclass ROC curves
        probs = pipe.predict_proba(Xte)

        plt.figure(figsize=(9, 7))

        for i, role in enumerate(labels.classes_):

            binary_target = (yte == i).astype(int)

            if len(np.unique(binary_target)) < 2:
                continue

            fp, tp, _ = roc_curve(
                binary_target,
                probs[:, i]
            )

            roc_auc = auc(fp, tp)

            plt.plot(
                fp,
                tp,
                label=f"{role}: {roc_auc:.2f}"
            )

        plt.plot([0, 1], [0, 1], "--")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(name + " One-vs-Rest ROC Curve")
        plt.legend(fontsize=8)
        plt.tight_layout()

        save(slug + "_roc")

    # 10. Random Forest feature importance
    plt.figure(figsize=(10, 7))

    imp = fitted["Random Forest"].named_steps[
        "model"
    ].feature_importances_

    feature_names = np.array(CAT + COUNTS)

    order = np.argsort(imp)

    plt.barh(
        feature_names[order],
        imp[order],
        color="steelblue"
    )

    plt.xlabel("Importance Score")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()

    save("feature_importance")

    # 11. Model performance comparison
    performance = pd.DataFrame(metrics).T

    performance[
        ["accuracy", "precision", "recall", "f1", "cv_mean"]
    ].plot.bar(
        figsize=(12, 7),
        ylim=(0, 1),
        rot=0
    )

    plt.ylabel("Score")
    plt.title("Machine Learning Model Comparison")
    plt.legend(loc="best")
    plt.tight_layout()

    save("performance_comparison")

    # 12. Select best model using training CV
    best = max(
        metrics,
        key=lambda name: metrics[name]["cv_mean"]
    )

    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)

    for name, result in metrics.items():

        print("\nModel:", name)

        print(
            "Training Accuracy:",
            f"{result['train_accuracy'] * 100:.2f}%"
        )

        print(
            "Test Accuracy:",
            f"{result['accuracy'] * 100:.2f}%"
        )

        print(
            "Precision:",
            f"{result['precision'] * 100:.2f}%"
        )

        print(
            "Recall:",
            f"{result['recall'] * 100:.2f}%"
        )

        print(
            "F1 Score:",
            f"{result['f1'] * 100:.2f}%"
        )

        print(
            "5-Fold CV:",
            f"{result['cv_mean'] * 100:.2f}% "
            f"+/- {result['cv_std'] * 100:.2f}%"
        )

    print("\nBest Model:", best)

    # 13. Build career skill profiles
    profiles = build_profiles(
        Xtr,
        pd.Series(
            labels.inverse_transform(ytr),
            index=Xtr.index
        )
    )

    # 14. Generate form options
    options = {
        c: sorted(Xtr[c].unique().tolist(), key=str)
        for c in CAT
    }

    # 15. Save model artifacts
    joblib.dump(
        {
            "model": fitted[best],
            "labels": labels,
            "profiles": profiles,
            "options": options,
            "name": best
        },
        ROOT / "models" / "model.joblib"
    )

    # 16. Save evaluation metrics
    with open(
        ROOT / "models" / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=2)

    print("\nModel saved successfully!")
    print("Evaluation metrics saved successfully!")
    print("Charts generated successfully!")

    # 17. Verify accuracy requirement
    if metrics[best]["accuracy"] >= 0.85:
        print("\n85% accuracy requirement achieved!")
    else:
        print("\n85% accuracy requirement not achieved.")

    print("\nTraining completed successfully.")
    print("Run 'python app.py' to launch the website.")


if __name__ == "__main__":
    main()
