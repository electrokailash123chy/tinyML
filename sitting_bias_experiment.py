import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical

import depthwise_separable_experiment as depthwise
import laying_target_experiment as upgraded


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "final_results" / "sitting_bias_experiment"
SEEDS = (42, 43, 44)
SITTING_CLASS_ID = 3
SITTING_WEIGHT_CANDIDATES = (1.0, 1.1, 1.2, 1.3)
MAX_MACRO_F1_LOSS = 0.005


def load_data():
    dataset_dir = upgraded.DATASET_DIR
    train_signals_dir = upgraded.TRAIN_SIGNALS_DIR
    test_signals_dir = upgraded.TEST_SIGNALS_DIR
    if not train_signals_dir.is_dir() or not test_signals_dir.is_dir():
        raise FileNotFoundError(
            f"UCI HAR signal folders were not found under {dataset_dir}."
        )

    X_all = upgraded.load_windows(train_signals_dir, "train")
    y_all = np.loadtxt(dataset_dir / "train" / "y_train.txt", dtype=int) - 1
    subjects = np.loadtxt(
        dataset_dir / "train" / "subject_train.txt", dtype=int
    )
    train_idx, val_idx = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42,
        ).split(X_all, y_all, groups=subjects)
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(
        X_all[train_idx].reshape(-1, 9)
    ).reshape(-1, 128, 9)
    X_val = scaler.transform(
        X_all[val_idx].reshape(-1, 9)
    ).reshape(-1, 128, 9)

    X_test = upgraded.load_windows(test_signals_dir, "test")
    y_test = np.loadtxt(dataset_dir / "test" / "y_test.txt", dtype=int) - 1
    full_scaler = StandardScaler()
    X_full_train = full_scaler.fit_transform(
        X_all.reshape(-1, 9)
    ).reshape(-1, 128, 9)
    X_test = full_scaler.transform(
        X_test.reshape(-1, 9)
    ).reshape(-1, 128, 9)
    return (
        X_train,
        y_all[train_idx],
        X_val,
        y_all[val_idx],
        X_full_train,
        y_all,
        X_test,
        y_test,
    )


def sample_weights(labels, sitting_weight):
    weights = np.ones(len(labels), dtype=np.float32)
    weights[labels == SITTING_CLASS_ID] = sitting_weight
    return weights


def train_model(module, X_train, y_train, X_val, y_val, seed, sitting_weight):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = module.build_model()
    history = model.fit(
        X_train,
        to_categorical(y_train, num_classes=len(upgraded.ACTIVITY_NAMES)),
        sample_weight=sample_weights(y_train, sitting_weight),
        validation_data=(
            X_val,
            to_categorical(y_val, num_classes=len(upgraded.ACTIVITY_NAMES)),
        ),
        epochs=30,
        batch_size=64,
        callbacks=module.training_callbacks("val_loss"),
        verbose=0,
    )
    predictions = np.argmax(model.predict(X_val, verbose=0), axis=1)
    return model, predictions, int(np.argmin(history.history["val_loss"]) + 1)


def save_rows(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validation_row(seed, weight, y_true, predictions, best_epoch):
    matrix = confusion_matrix(
        y_true, predictions, labels=upgraded.CLASS_IDS
    )
    per_class_f1 = f1_score(
        y_true,
        predictions,
        labels=upgraded.CLASS_IDS,
        average=None,
        zero_division=0,
    )
    return {
        "seed": seed,
        "sitting_weight": weight,
        "best_epoch": best_epoch,
        "accuracy": float(np.mean(y_true == predictions)),
        "macro_f1": float(np.mean(per_class_f1)),
        "sitting_f1": float(per_class_f1[SITTING_CLASS_ID]),
        "sitting_recall": float(
            matrix[SITTING_CLASS_ID, SITTING_CLASS_ID]
            / matrix[SITTING_CLASS_ID].sum()
        ),
        "sitting_to_standing": int(matrix[SITTING_CLASS_ID, 4]),
        "standing_to_sitting": int(matrix[4, SITTING_CLASS_ID]),
    }


def select_sitting_weight(rows):
    baseline = [row for row in rows if row["sitting_weight"] == 1.0]
    baseline_sitting_f1 = float(np.mean([row["sitting_f1"] for row in baseline]))
    baseline_macro_f1 = float(np.mean([row["macro_f1"] for row in baseline]))
    eligible = []
    for weight in SITTING_WEIGHT_CANDIDATES:
        if weight == 1.0:
            continue
        candidate = [row for row in rows if row["sitting_weight"] == weight]
        mean_sitting_f1 = float(np.mean([row["sitting_f1"] for row in candidate]))
        mean_macro_f1 = float(np.mean([row["macro_f1"] for row in candidate]))
        if (
            mean_sitting_f1 > baseline_sitting_f1
            and mean_macro_f1 >= baseline_macro_f1 - MAX_MACRO_F1_LOSS
        ):
            eligible.append((mean_sitting_f1, weight))
    return max(eligible)[1] if eligible else 1.0


def test_metrics(
    module, architecture, seed, sitting_weight, model, X_full_train, X_test, y_test
):
    float32_content = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    int8_content = module.convert_to_int8(model, X_full_train)
    results = []
    for format_name, model_content in (
        ("float32", float32_content),
        ("int8", int8_content),
    ):
        predictions, input_type, output_type = module.predict_with_tflite(
            model_content, X_test
        )
        if format_name == "int8" and (
            input_type != np.int8 or output_type != np.int8
        ):
            raise RuntimeError(
                f"{architecture} seed {seed} did not convert to full int8."
            )
        matrix = confusion_matrix(
            y_test, predictions, labels=upgraded.CLASS_IDS
        )
        per_class_f1 = f1_score(
            y_test,
            predictions,
            labels=upgraded.CLASS_IDS,
            average=None,
            zero_division=0,
        )
        results.append(
            {
                "architecture": architecture,
                "seed": seed,
                "sitting_weight": sitting_weight,
                "format": format_name,
                "accuracy": float(np.mean(y_test == predictions)),
                "macro_f1": float(np.mean(per_class_f1)),
                "sitting_precision": float(
                    matrix[SITTING_CLASS_ID, SITTING_CLASS_ID]
                    / max(matrix[:, SITTING_CLASS_ID].sum(), 1)
                ),
                "sitting_recall": float(
                    matrix[SITTING_CLASS_ID, SITTING_CLASS_ID]
                    / matrix[SITTING_CLASS_ID].sum()
                ),
                "sitting_f1": float(per_class_f1[SITTING_CLASS_ID]),
                "standing_f1": float(per_class_f1[4]),
                "sitting_to_standing": int(matrix[SITTING_CLASS_ID, 4]),
                "standing_to_sitting": int(matrix[4, SITTING_CLASS_ID]),
                "model_size_kib": len(model_content) / 1024,
            }
        )
    return results


def aggregate_test_metrics(rows):
    keys = ("architecture", "sitting_weight", "format")
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, []).append(row)

    aggregate_rows = []
    for key, group in grouped.items():
        aggregate = dict(zip(keys, key))
        aggregate["seed_count"] = len(group)
        for metric in (
            "accuracy",
            "macro_f1",
            "sitting_precision",
            "sitting_recall",
            "sitting_f1",
            "standing_f1",
            "sitting_to_standing",
            "standing_to_sitting",
            "model_size_kib",
        ):
            values = np.asarray([row[metric] for row in group], dtype=float)
            aggregate[f"{metric}_mean"] = float(np.mean(values))
            aggregate[f"{metric}_std"] = float(np.std(values, ddof=1))
        aggregate_rows.append(aggregate)
    return aggregate_rows


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_full_train,
        y_all,
        X_test,
        y_test,
    ) = load_data()

    validation_rows = []
    for seed in SEEDS:
        for weight in SITTING_WEIGHT_CANDIDATES:
            model, predictions, best_epoch = train_model(
                upgraded,
                X_train,
                y_train,
                X_val,
                y_val,
                seed,
                weight,
            )
            validation_rows.append(
                validation_row(seed, weight, y_val, predictions, best_epoch)
            )
            save_rows(
                RESULTS_DIR / "sitting_weight_validation.csv",
                validation_rows,
                tuple(validation_rows[0]),
            )
            print(
                f"Validation seed={seed}, sitting_weight={weight:.1f}: "
                f"SITTING F1={validation_rows[-1]['sitting_f1']:.4f}, "
                f"macro F1={validation_rows[-1]['macro_f1']:.4f}",
                flush=True,
            )
            del model

    selected_weight = select_sitting_weight(validation_rows)
    print(
        f"Validation-selected SITTING weight: {selected_weight:.1f}",
        flush=True,
    )

    test_rows = []
    for architecture, module in (
        ("upgraded", upgraded),
        ("depthwise_separable", depthwise),
    ):
        for sitting_weight in sorted({1.0, selected_weight}):
            for seed in SEEDS:
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = module.build_model()
                model.fit(
                    X_full_train,
                    to_categorical(
                        y_all, num_classes=len(upgraded.ACTIVITY_NAMES)
                    ),
                    sample_weight=sample_weights(y_all, sitting_weight),
                    epochs=30,
                    batch_size=64,
                    callbacks=module.training_callbacks("loss"),
                    verbose=0,
                )
                test_rows.extend(
                    test_metrics(
                        module,
                        architecture,
                        seed,
                        sitting_weight,
                        model,
                        X_full_train,
                        X_test,
                        y_test,
                    )
                )
                save_rows(
                    RESULTS_DIR / "multi_seed_test_metrics.csv",
                    test_rows,
                    tuple(test_rows[0]),
                )
                print(
                    f"Tested {architecture}, seed={seed}, "
                    f"sitting_weight={sitting_weight:.1f}",
                    flush=True,
                )
                del model

    aggregate_rows = aggregate_test_metrics(test_rows)
    save_rows(
        RESULTS_DIR / "multi_seed_test_summary.csv",
        aggregate_rows,
        tuple(aggregate_rows[0]),
    )
    (RESULTS_DIR / "selection.txt").write_text(
        "SITTING weighting was selected using only subject-held-out "
        "validation results from the upgraded model.\n"
        f"Seeds: {', '.join(map(str, SEEDS))}\n"
        f"Candidate SITTING weights: {', '.join(map(str, SITTING_WEIGHT_CANDIDATES))}\n"
        f"Selection rule: improve mean validation SITTING F1 without reducing "
        f"mean validation macro F1 by more than {MAX_MACRO_F1_LOSS:.3f}.\n"
        f"Selected SITTING weight: {selected_weight:.1f}\n",
        encoding="utf-8",
    )
    print(f"Saved seed and SITTING-weight results under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
