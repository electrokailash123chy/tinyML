from pathlib import Path
import csv

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    MaxPooling1D,
    SeparableConv1D,
)
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "final_results"
DATASET_DIR = PROJECT_DIR / "UCI HAR Dataset"
TRAIN_SIGNALS_DIR = DATASET_DIR / "train" / "Inertial Signals"
TEST_SIGNALS_DIR = DATASET_DIR / "test" / "Inertial Signals"
MODEL_PREFIX = "har_9axis_depthwise_separable"
FLOAT32_MODEL_PATH = RESULTS_DIR / f"{MODEL_PREFIX}_float32.tflite"
INT8_MODEL_PATH = RESULTS_DIR / f"{MODEL_PREFIX}_int8.tflite"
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
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
)


def load_windows(signals_dir, split):
    arrays = [np.loadtxt(signals_dir / f"{axis}_{split}.txt") for axis in AXES]
    return np.stack(arrays, axis=2).astype(np.float32)


def build_model():
    inputs = Input(shape=(128, 9))
    x = SeparableConv1D(
        32, kernel_size=5, padding="same", use_bias=False
    )(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling1D(pool_size=2)(x)

    x = SeparableConv1D(
        64, kernel_size=5, padding="same", use_bias=False
    )(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling1D(pool_size=2)(x)

    x = SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    outputs = Dense(len(ACTIVITY_NAMES), activation="softmax")(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def training_callbacks(monitor):
    return [
        ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=5),
        EarlyStopping(
            monitor=monitor,
            patience=12,
            restore_best_weights=True,
        ),
    ]


def convert_to_int8(model, representative_data):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for sample in representative_data[: min(len(representative_data), 200)]:
            yield [sample[np.newaxis, ...].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def predict_with_tflite(model_content, inputs):
    interpreter = tf.lite.Interpreter(model_content=model_content)
    input_index = interpreter.get_input_details()[0]["index"]
    interpreter.resize_tensor_input(
        input_index, [len(inputs), *inputs.shape[1:]], strict=False
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    model_inputs = inputs
    if input_detail["dtype"] == np.int8:
        scale, zero_point = input_detail["quantization"]
        if scale <= 0:
            raise ValueError("The int8 model input has an invalid quantization scale.")
        limits = np.iinfo(np.int8)
        model_inputs = np.clip(
            np.rint(inputs / scale + zero_point),
            limits.min,
            limits.max,
        ).astype(np.int8)
    else:
        model_inputs = inputs.astype(input_detail["dtype"])

    interpreter.set_tensor(input_detail["index"], model_inputs)
    interpreter.invoke()
    predictions = np.argmax(
        interpreter.get_tensor(output_detail["index"]), axis=1
    )
    return predictions, input_detail["dtype"], output_detail["dtype"]


def save_report_artifacts(model_name, y_test, predictions):
    prefix = f"{MODEL_PREFIX}_{model_name}"
    report_data = classification_report(
        y_test,
        predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
        output_dict=True,
    )
    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=CLASS_IDS)
    (RESULTS_DIR / f"{prefix}_classification_report.txt").write_text(
        f"Official UCI HAR test classification report ({model_name})\n\n"
        f"{report.rstrip()}\n",
        encoding="utf-8",
    )
    with (RESULTS_DIR / f"{prefix}_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("activity", "precision", "recall", "f1_score", "support"),
        )
        writer.writeheader()
        for activity in ACTIVITY_NAMES:
            scores = report_data[activity]
            writer.writerow(
                {
                    "activity": activity,
                    "precision": scores["precision"],
                    "recall": scores["recall"],
                    "f1_score": scores["f1-score"],
                    "support": int(scores["support"]),
                }
            )
    with (RESULTS_DIR / f"{prefix}_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["true_activity/predicted_activity", *ACTIVITY_NAMES])
        for activity, row in zip(ACTIVITY_NAMES, matrix):
            writer.writerow([activity, *row.tolist()])
    return report


def main():
    if not TRAIN_SIGNALS_DIR.is_dir() or not TEST_SIGNALS_DIR.is_dir():
        raise FileNotFoundError(
            f"UCI HAR signal folders were not found under {DATASET_DIR}."
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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
        X_all[train_idx].reshape(-1, 9)
    ).reshape(-1, 128, 9)
    X_val = scaler.transform(
        X_all[val_idx].reshape(-1, 9)
    ).reshape(-1, 128, 9)
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]
    y_train_one_hot = to_categorical(y_train, num_classes=len(ACTIVITY_NAMES))
    y_val_one_hot = to_categorical(y_val, num_classes=len(ACTIVITY_NAMES))

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    validation_model = build_model()
    history = validation_model.fit(
        X_train,
        y_train_one_hot,
        validation_data=(X_val, y_val_one_hot),
        epochs=30,
        batch_size=64,
        callbacks=training_callbacks("val_loss"),
        verbose=0,
    )
    val_predictions = np.argmax(validation_model.predict(X_val, verbose=0), axis=1)
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    validation_report = classification_report(
        y_val,
        val_predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
    )
    print(f"Subject-held-out validation report (best epoch {best_epoch}):")
    print(validation_report)

    X_test = load_windows(TEST_SIGNALS_DIR, "test")
    y_test = np.loadtxt(DATASET_DIR / "test" / "y_test.txt", dtype=int) - 1
    full_scaler = StandardScaler()
    X_full_train = full_scaler.fit_transform(
        X_all.reshape(-1, 9)
    ).reshape(-1, 128, 9)
    X_test = full_scaler.transform(X_test.reshape(-1, 9)).reshape(-1, 128, 9)
    y_all_one_hot = to_categorical(y_all, num_classes=len(ACTIVITY_NAMES))

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    final_model = build_model()
    final_history = final_model.fit(
        X_full_train,
        y_all_one_hot,
        epochs=30,
        batch_size=64,
        callbacks=training_callbacks("loss"),
        verbose=0,
    )
    float32_content = tf.lite.TFLiteConverter.from_keras_model(
        final_model
    ).convert()
    int8_content = convert_to_int8(final_model, X_full_train)
    FLOAT32_MODEL_PATH.write_bytes(float32_content)
    INT8_MODEL_PATH.write_bytes(int8_content)

    float32_predictions, float32_input_type, float32_output_type = (
        predict_with_tflite(float32_content, X_test)
    )
    int8_predictions, int8_input_type, int8_output_type = predict_with_tflite(
        int8_content, X_test
    )
    if int8_input_type != np.int8 or int8_output_type != np.int8:
        raise RuntimeError("The int8 TFLite model must have int8 inputs and outputs.")

    float32_report = save_report_artifacts(
        "float32", y_test, float32_predictions
    )
    int8_report = save_report_artifacts(
        "int8", y_test, int8_predictions
    )
    float32_size = len(float32_content)
    int8_size = len(int8_content)
    result_lines = [
        "Pure depthwise-separable 1D CNN: float32 and full-int8 results",
        "Input: 128 time steps x 9 UCI HAR inertial channels",
        "Architecture: SeparableConv1D layers only; no regular Conv1D, residual, or attention blocks",
        "Fair-comparison setup: seed 42, subject split random_state=42, StandardScaler, Adam 1e-3, label_smoothing=0.05, batch size 64, maximum 30 epochs",
        f"Parameters: {final_model.count_params()}",
        f"Final fit stopped after {len(final_history.history['loss'])} epochs",
        "Quantization: full integer int8 with representative training data",
        "",
        "TFLite model comparison:",
        f"float32: input={np.dtype(float32_input_type).name}, output={np.dtype(float32_output_type).name}, size={float32_size / 1024:.1f} KiB ({FLOAT32_MODEL_PATH.name})",
        f"int8: input={np.dtype(int8_input_type).name}, output={np.dtype(int8_output_type).name}, size={int8_size / 1024:.1f} KiB ({INT8_MODEL_PATH.name})",
        f"int8 file-size reduction: {(1 - int8_size / float32_size) * 100:.1f}%",
        "",
        f"Subject-held-out validation report (best epoch {best_epoch}):",
        validation_report.rstrip(),
        "",
        "Official test comparison:",
        f"float32 accuracy={np.mean(float32_predictions == y_test):.4f}, macro F1={f1_score(y_test, float32_predictions, average='macro'):.4f}",
        f"int8 accuracy={np.mean(int8_predictions == y_test):.4f}, macro F1={f1_score(y_test, int8_predictions, average='macro'):.4f}",
        "",
        "Official test float32 classification report:",
        float32_report.rstrip(),
        "",
        "Official test int8 classification report:",
        int8_report.rstrip(),
        "",
        "Comparison context: the existing 9-axis model uses the same train/validation/test protocol and training settings; its architecture differs.",
        "Existing upgraded reference test metrics: float32 accuracy=0.9467, macro F1=0.9469; int8 accuracy=0.9444, macro F1=0.9445.",
        "",
    ]
    result_contents = "\n".join(result_lines)
    (RESULTS_DIR / f"{MODEL_PREFIX}_results.txt").write_text(
        result_contents, encoding="utf-8"
    )
    print("\nOfficial test float32 classification report:")
    print(float32_report)
    print("\nOfficial test int8 classification report:")
    print(int8_report)
    print(f"Saved depthwise-separable results under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
