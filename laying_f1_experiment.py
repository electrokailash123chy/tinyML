from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "UCI HAR Dataset"
TRAIN_SIGNALS_DIR = DATASET_DIR / "train" / "Inertial Signals"
TEST_SIGNALS_DIR = DATASET_DIR / "test" / "Inertial Signals"
ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
CLASS_IDS = np.arange(len(ACTIVITY_NAMES))
AXES = (
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)
LAYING_WEIGHTS = (1.25, 1.26, 1.27, 1.28, 1.29, 1.30)


def load_windows(signals_dir, split):
    arrays = [
        np.loadtxt(signals_dir / f"{axis}_{split}.txt")
        for axis in AXES
    ]
    return np.stack(arrays, axis=2).astype(np.float32)


def build_model():
    model = Sequential(
        [
            Input(shape=(128, 6)),
            Conv1D(32, kernel_size=5, activation="relu"),
            MaxPooling1D(pool_size=2),
            Conv1D(64, kernel_size=5, activation="relu"),
            GlobalAveragePooling1D(),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(6, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )
    return model


def train_candidate(
    weight, X_train, y_train, X_val, y_val, y_train_one_hot, y_val_one_hot
):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = build_model()
    sample_weights = np.where(y_train == 5, weight, 1.0)
    history = model.fit(
        X_train,
        y_train_one_hot,
        sample_weight=sample_weights,
        validation_data=(X_val, y_val_one_hot),
        epochs=30,
        batch_size=64,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
            )
        ],
        verbose=0,
    )
    predictions = np.argmax(model.predict(X_val, verbose=0), axis=1)
    scores = f1_score(
        y_val,
        predictions,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return {"weight": weight, "scores": scores, "epochs": best_epoch}


def main():
    if not TRAIN_SIGNALS_DIR.is_dir() or not TEST_SIGNALS_DIR.is_dir():
        raise FileNotFoundError(
            f"UCI HAR signal folders were not found under {DATASET_DIR}."
        )

    X_all = load_windows(TRAIN_SIGNALS_DIR, "train")
    y_all = np.loadtxt(DATASET_DIR / "train" / "y_train.txt", dtype=int) - 1
    subjects = np.loadtxt(
        DATASET_DIR / "train" / "subject_train.txt", dtype=int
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
        X_all[train_idx].reshape(-1, 6)
    ).reshape(-1, 128, 6)
    X_val = scaler.transform(
        X_all[val_idx].reshape(-1, 6)
    ).reshape(-1, 128, 6)
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]
    y_train_one_hot = to_categorical(y_train, num_classes=6)
    y_val_one_hot = to_categorical(y_val, num_classes=6)

    weights = (1.0,) + LAYING_WEIGHTS
    results = [
        train_candidate(
            weight,
            X_train,
            y_train,
            X_val,
            y_val,
            y_train_one_hot,
            y_val_one_hot,
        )
        for weight in weights
    ]
    baseline = results[0]
    print("Subject-held-out validation F1:")
    for result in results:
        print(f"\nLAYING weight={result['weight']:.2f}, best epoch={result['epochs']}")
        for name, score in zip(ACTIVITY_NAMES, result["scores"]):
            print(f"  {name}: {score:.3f}")

    eligible = [
        result
        for result in results[1:]
        if result["scores"][5] > baseline["scores"][5]
        and np.all(result["scores"][:5] >= baseline["scores"][:5])
    ]
    if not eligible:
        print(
            "\nNo weight in 1.25–1.30 improved LAYING F1 without reducing "
            "another activity on validation. The baseline remains unchanged."
        )
        return

    selected = max(eligible, key=lambda result: result["scores"][5])
    print(f"\nValidation-selected LAYING weight: {selected['weight']:.2f}")

    X_test = load_windows(TEST_SIGNALS_DIR, "test")
    y_test = np.loadtxt(DATASET_DIR / "test" / "y_test.txt", dtype=int) - 1
    full_scaler = StandardScaler()
    X_full_train = full_scaler.fit_transform(
        X_all.reshape(-1, 6)
    ).reshape(-1, 128, 6)
    X_test = full_scaler.transform(
        X_test.reshape(-1, 6)
    ).reshape(-1, 128, 6)
    y_all_one_hot = to_categorical(y_all, num_classes=6)
    test_scores = {}

    for weight, epochs in (
        (1.0, baseline["epochs"]),
        (selected["weight"], selected["epochs"]),
    ):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        model = build_model()
        sample_weights = np.where(y_all == 5, weight, 1.0)
        model.fit(
            X_full_train,
            y_all_one_hot,
            sample_weight=sample_weights,
            epochs=epochs,
            batch_size=64,
            verbose=0,
        )
        predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
        test_scores[weight] = f1_score(
            y_test,
            predictions,
            labels=CLASS_IDS,
            average=None,
            zero_division=0,
        )
        print(f"\nOfficial test report for LAYING weight={weight:.2f}:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=CLASS_IDS,
                target_names=ACTIVITY_NAMES,
                zero_division=0,
            )
        )

    baseline_test = test_scores[1.0]
    candidate_test = test_scores[selected["weight"]]
    if (
        candidate_test[5] > baseline_test[5]
        and np.all(candidate_test[:5] >= baseline_test[:5])
    ):
        print(
            "\nPASS: LAYING F1 improved and no other activity's test F1 decreased."
        )
    else:
        print(
            "\nNOT ACCEPTED: the official test did not confirm a no-regression "
            "LAYING improvement. Keep the baseline."
        )


if __name__ == "__main__":
    main()
