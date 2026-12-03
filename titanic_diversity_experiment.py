from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
SEED = 2026
N_ESTIMATORS = 25


class TreeVoteEnsemble(ClassifierMixin, BaseEstimator):
    """Decision-tree ensemble with hard majority voting.

    variation="identical": every tree sees all rows and all features.
    variation="seeded": every tree sees all rows and all features, but has a
        different random seed for tie-breaking.
    variation="bootstrap_features": each tree uses a bootstrap sample and a
        random square-root-sized feature subset at every split.
    """

    def __init__(
        self,
        n_estimators: int = 25,
        variation: str = "identical",
        random_state: int = 42,
        min_samples_leaf: int = 3,
    ) -> None:
        self.n_estimators = n_estimators
        self.variation = variation
        self.random_state = random_state
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TreeVoteEnsemble":
        if self.variation not in {"identical", "seeded", "bootstrap_features"}:
            raise ValueError(f"Unknown variation: {self.variation}")

        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("This experiment expects a binary classification target.")

        self.estimators_ = []
        self.bootstrap_indices_ = []
        rng = np.random.default_rng(self.random_state)

        for tree_index in range(self.n_estimators):
            if self.variation == "bootstrap_features":
                while True:
                    sample_indices = rng.integers(0, len(X), size=len(X))
                    if np.unique(y[sample_indices]).size == 2:
                        break
                max_features = "sqrt"
                tree_seed = int(rng.integers(0, 2**31 - 1))
            else:
                sample_indices = np.arange(len(X))
                max_features = 1.0
                tree_seed = self.random_state
                if self.variation == "seeded":
                    tree_seed += tree_index

            tree = DecisionTreeClassifier(
                random_state=tree_seed,
                max_features=max_features,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X[sample_indices], y[sample_indices])
            self.estimators_.append(tree)
            self.bootstrap_indices_.append(sample_indices)

        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        return self

    def predict_members(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.column_stack([tree.predict(X) for tree in self.estimators_])

    def predict(self, X: np.ndarray) -> np.ndarray:
        member_predictions = self.predict_members(X)
        counts = np.zeros((len(X), len(self.classes_)), dtype=int)
        for class_position, class_value in enumerate(self.classes_):
            counts[:, class_position] = np.sum(member_predictions == class_value, axis=1)
        return self.classes_[np.argmax(counts, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        class_counts = np.zeros((len(X), len(self.classes_)), dtype=float)
        for tree in self.estimators_:
            for local_position, class_value in enumerate(tree.classes_):
                class_position = int(
                    np.flatnonzero(self.classes_ == class_value)[0]
                )
                class_counts[:, class_position] += tree.predict_proba(X)[
                    :, local_position
                ]
        return class_counts / len(self.estimators_)


MODEL_SPECS = {
    "单决策树": {"kind": "single"},
    "低多样性投票": {"kind": "ensemble", "variation": "seeded"},
    "高多样性投票": {"kind": "ensemble", "variation": "bootstrap_features"},
}
MODEL_LABELS_EN = {
    "单决策树": "Single tree",
    "低多样性投票": "Low-diversity vote",
    "高多样性投票": "High-diversity vote",
}


def load_titanic() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(DATA_PATH)
    frame = frame.copy()

    frame["family_size"] = frame["sibsp"] + frame["parch"] + 1
    frame["fare_per_person"] = frame["fare"] / frame["family_size"]
    frame["is_alone"] = (frame["family_size"] == 1).astype(int)
    frame["has_cabin"] = frame["deck"].notna().astype(int)
    frame["deck"] = frame["deck"].fillna("Unknown")
    frame["embarked"] = frame["embarked"].fillna("Unknown")

    feature_columns = [
        "pclass",
        "sex",
        "age",
        "sibsp",
        "parch",
        "fare",
        "embarked",
        "who",
        "deck",
        "family_size",
        "fare_per_person",
        "is_alone",
        "has_cabin",
    ]
    return frame[feature_columns], frame["survived"]


def build_preprocessor() -> ColumnTransformer:
    numeric_features = [
        "age",
        "sibsp",
        "parch",
        "fare",
        "family_size",
        "fare_per_person",
    ]
    categorical_features = ["pclass", "sex", "embarked", "who", "deck"]
    binary_features = ["is_alone", "has_cabin"]

    return ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("binary", "passthrough", binary_features),
        ],
        remainder="drop",
    )


def make_model(
    spec: dict[str, str], fold_seed: int
) -> DecisionTreeClassifier | TreeVoteEnsemble:
    if spec["kind"] == "single":
        return DecisionTreeClassifier(
            random_state=fold_seed,
            min_samples_leaf=3,
        )

    return TreeVoteEnsemble(
        n_estimators=N_ESTIMATORS,
        variation=spec["variation"],
        random_state=fold_seed,
        min_samples_leaf=3,
    )


def metric_bundle(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "auc": roc_auc_score(y_true, y_score),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def pairwise_disagreement(member_predictions: np.ndarray) -> float:
    n_members = member_predictions.shape[1]
    if n_members < 2:
        return 0.0
    disagreements = []
    for left in range(n_members - 1):
        for right in range(left + 1, n_members):
            disagreements.append(
                np.mean(member_predictions[:, left] != member_predictions[:, right])
            )
    return float(np.mean(disagreements))


def run_cross_validation(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    fold_rows = []

    for fold_number, (train_index, test_index) in enumerate(cv.split(X, y), start=1):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index].to_numpy(), y.iloc[test_index].to_numpy()

        for model_name, spec in MODEL_SPECS.items():
            fold_seed = SEED + fold_number * 101
            pipeline = Pipeline(
                [
                    ("preprocess", build_preprocessor()),
                    ("model", make_model(spec, fold_seed)),
                ]
            )
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_score = pipeline.predict_proba(X_test)[:, 1]
            metrics = metric_bundle(y_test, y_pred, y_score)

            transformed_test = pipeline.named_steps["preprocess"].transform(X_test)
            final_model = pipeline.named_steps["model"]
            if isinstance(final_model, TreeVoteEnsemble):
                members = final_model.predict_members(transformed_test)
                member_scores = np.column_stack(
                    [
                        tree.predict_proba(transformed_test)[:, 1]
                        for tree in final_model.estimators_
                    ]
                )
                diversity = pairwise_disagreement(members)
                member_accuracy = float(
                    np.mean(members == y_test.reshape(-1, 1))
                )
                member_f1 = float(
                    np.mean(
                        [
                            f1_score(y_test, members[:, index], pos_label=1)
                            for index in range(members.shape[1])
                        ]
                    )
                )
                member_auc = float(
                    np.mean(
                        [
                            roc_auc_score(y_test, member_scores[:, index])
                            for index in range(member_scores.shape[1])
                        ]
                    )
                )
            else:
                diversity = np.nan
                member_accuracy = metrics["accuracy"]
                member_f1 = metrics["f1"]
                member_auc = metrics["auc"]

            fold_rows.append(
                {
                    "fold": fold_number,
                    "model": model_name,
                    **metrics,
                    "member_accuracy": member_accuracy,
                    "member_f1": member_f1,
                    "member_auc": member_auc,
                    "pairwise_disagreement": diversity,
                }
            )

    fold_metrics = pd.DataFrame(fold_rows)
    summary = (
        fold_metrics.groupby("model", sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
            auc_mean=("auc", "mean"),
            auc_sd=("auc", "std"),
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            member_accuracy_mean=("member_accuracy", "mean"),
            member_f1_mean=("member_f1", "mean"),
            member_auc_mean=("member_auc", "mean"),
            disagreement_mean=("pairwise_disagreement", "mean"),
            disagreement_sd=("pairwise_disagreement", "std"),
        )
        .reset_index()
    )
    return fold_metrics, summary


def plot_cv_boxplots(fold_metrics: pd.DataFrame) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1", "F1 score"),
        ("auc", "ROC AUC"),
    ]
    colors = ["#7F8C8D", "#5B8DB8", "#C96A4B"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    labels = list(MODEL_SPECS)

    for axis, (metric, title) in zip(axes, metrics):
        data = [
            fold_metrics.loc[fold_metrics["model"] == label, metric].to_numpy()
            for label in labels
        ]
        box = axis.boxplot(
            data,
            patch_artist=True,
            widths=0.56,
            showfliers=False,
            medianprops={"color": "#17202A", "linewidth": 1.5},
            whiskerprops={"color": "#566573"},
            capprops={"color": "#566573"},
        )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.72)
            patch.set_edgecolor("#566573")
        for position, values in enumerate(data, start=1):
            jitter = np.random.default_rng(SEED + position).uniform(
                -0.09, 0.09, size=len(values)
            )
            axis.scatter(
                position + jitter,
                values,
                s=8,
                color="#1B2631",
                alpha=0.35,
                linewidths=0,
            )
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.set_xticks(range(1, len(labels) + 1), ["Single\ntree", "Low\ndiversity", "High\ndiversity"])
        axis.grid(axis="y", color="#E5E7E9", linewidth=0.8)
        axis.set_axisbelow(True)
        upper = max(np.max(values) for values in data)
        lower = min(np.min(values) for values in data)
        padding = max((upper - lower) * 0.14, 0.012)
        axis.set_ylim(lower - padding, upper + padding)
        for spine in ["top", "right"]:
            axis.spines[spine].set_visible(False)

    fig.suptitle(
        "Repeated 5-fold cross-validation distributions (50 folds)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT_DIR / "fig1_cv_metric_distributions.png", dpi=240)
    plt.close(fig)


def plot_representative_test(
    y_test: np.ndarray, predictions: dict[str, np.ndarray], score_tables: dict[str, np.ndarray]
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    colors = ["#7F8C8D", "#5B8DB8", "#C96A4B"]

    for axis, (model_name, y_pred), color in zip(
        axes, predictions.items(), colors
    ):
        matrix = confusion_matrix(y_test, y_pred)
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        for row in range(2):
            for column in range(2):
                value = matrix[row, column]
                text_color = "white" if value > matrix.max() * 0.55 else "#17202A"
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color=text_color,
                    fontweight="bold",
                )
        axis.set_title(MODEL_LABELS_EN[model_name], fontsize=12, fontweight="bold")
        axis.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        axis.set_yticks([0, 1], ["True 0", "True 1"])
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle(
        "Holdout confusion matrices (25% test set)",
        fontsize=14,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.91, top=0.83, bottom=0.13, wspace=0.16)
    fig.savefig(OUTPUT_DIR / "fig2_holdout_confusion_matrices.png", dpi=240)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 5.4))
    for (model_name, y_score), color in zip(score_tables.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc_value = roc_auc_score(y_test, y_score)
        axis.plot(
            fpr,
            tpr,
            label=f"{MODEL_LABELS_EN[model_name]} (AUC={auc_value:.3f})",
            color=color,
            linewidth=2.1,
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#ABB2B9", linewidth=1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Holdout ROC curves", fontsize=14, fontweight="bold")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(color="#E5E7E9", linewidth=0.8)
    for spine in ["top", "right"]:
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig3_holdout_roc_curves.png", dpi=240)
    plt.close(fig)

    rows = []
    for model_name, y_pred in predictions.items():
        y_score = score_tables[model_name]
        rows.append({"model": model_name, **metric_bundle(y_test, y_pred, y_score)})
    return pd.DataFrame(rows)


def run_holdout_diagnostics(
    X: pd.DataFrame, y: pd.Series, summary: pd.DataFrame
) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=SEED,
    )
    y_test_array = y_test.to_numpy()
    predictions = {}
    score_tables = {}
    diversity_rows = []

    for model_name, spec in MODEL_SPECS.items():
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                ("model", make_model(spec, SEED + 17)),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions[model_name] = pipeline.predict(X_test)
        score_tables[model_name] = pipeline.predict_proba(X_test)[:, 1]

        final_model = pipeline.named_steps["model"]
        if isinstance(final_model, TreeVoteEnsemble):
            transformed_test = pipeline.named_steps["preprocess"].transform(X_test)
            members = final_model.predict_members(transformed_test)
            member_accuracy = float(np.mean(members == y_test_array.reshape(-1, 1)))
            diversity = pairwise_disagreement(members)
        else:
            member_accuracy = accuracy_score(y_test_array, predictions[model_name])
            diversity = np.nan
        diversity_rows.append(
            {
                "model": model_name,
                "holdout_accuracy": accuracy_score(
                    y_test_array, predictions[model_name]
                ),
                "holdout_member_accuracy": member_accuracy,
                "holdout_disagreement": diversity,
            }
        )

    holdout_metrics = plot_representative_test(
        y_test_array, predictions, score_tables
    )
    holdout_metrics = holdout_metrics.merge(
        pd.DataFrame(diversity_rows), on="model", how="left"
    )
    holdout_metrics.to_csv(
        OUTPUT_DIR / "holdout_metrics.csv", index=False, encoding="utf-8-sig"
    )

    fixed_diversity = pd.DataFrame(diversity_rows)
    fig, axis = plt.subplots(figsize=(7.2, 4.3))
    plot_data = fixed_diversity.dropna(subset=["holdout_disagreement"])
    plot_labels = [MODEL_LABELS_EN[name] for name in plot_data["model"]]
    bars = axis.bar(
        plot_labels,
        plot_data["holdout_disagreement"],
        color=["#5B8DB8", "#C96A4B"],
        width=0.55,
    )
    for bar in bars:
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axis.set_ylabel("Mean pairwise prediction disagreement")
    axis.set_title("Diversity of tree members on the holdout set", fontsize=13, fontweight="bold")
    axis.set_ylim(0, max(plot_data["holdout_disagreement"]) * 1.25)
    axis.grid(axis="y", color="#E5E7E9", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in ["top", "right"]:
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig4_holdout_tree_diversity.png", dpi=240)
    plt.close(fig)

    diagnostic = summary[
        [
            "model",
            "accuracy_mean",
            "accuracy_sd",
            "member_accuracy_mean",
            "disagreement_mean",
            "disagreement_sd",
        ]
    ].copy()
    diagnostic["aggregation_gain"] = (
        diagnostic["accuracy_mean"] - diagnostic["member_accuracy_mean"]
    )
    diagnostic.to_csv(
        OUTPUT_DIR / "diversity_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return holdout_metrics


def save_dataset_summary(X: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    raw = pd.read_csv(DATA_PATH)
    summary = {
        "dataset": "Titanic survival",
        "rows": int(len(X)),
        "input_features_before_encoding": int(X.shape[1]),
        "survived_count": int(y.sum()),
        "died_count": int((1 - y).sum()),
        "survival_rate": float(y.mean()),
        "missing_values_in_model_input": {
            column: int(count)
            for column, count in X.isna().sum().items()
            if count > 0
        },
        "missing_values_in_original_source": {
            column: int(count)
            for column, count in raw.isna().sum().items()
            if count > 0
        },
        "feature_columns": list(X.columns),
        "cv_protocol": "RepeatedStratifiedKFold(n_splits=5, n_repeats=10)",
        "tree_count_per_ensemble": N_ESTIMATORS,
        "random_seed": SEED,
    }
    with (OUTPUT_DIR / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_titanic()
    data_summary = save_dataset_summary(X, y)

    fold_metrics, summary = run_cross_validation(X, y)
    fold_metrics.to_csv(OUTPUT_DIR / "cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "cv_metric_summary.csv", index=False, encoding="utf-8-sig")

    plot_cv_boxplots(fold_metrics)
    holdout_metrics = run_holdout_diagnostics(X, y, summary)

    report = {
        "dataset": data_summary,
        "cross_validation_summary": summary.round(6).to_dict(orient="records"),
        "holdout_metrics": holdout_metrics.round(6).to_dict(orient="records"),
    }
    with (OUTPUT_DIR / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(summary.round(4).to_string(index=False))
    print("\nHoldout metrics:")
    print(holdout_metrics.round(4).to_string(index=False))
    print(f"\nOutputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
