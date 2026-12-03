from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Add,
    Activation,
    BatchNormalization,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    Input,
    MaxPooling1D,
    Multiply,
    Reshape,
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
FLOAT32_MODEL_PATH = RESULTS_DIR / "har_9axis_1dcnn_float32.tflite"
INT8_MODEL_PATH = RESULTS_DIR / "har_9axis_1dcnn_upgraded_int8.tflite"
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
    arrays = [
        np.loadtxt(signals_dir / f"{axis}_{split}.txt")
        for axis in AXES
    ]
    return np.stack(arrays, axis=2).astype(np.float32)


def build_model():
    inputs = Input(shape=(128, 9))
    x = Conv1D(
        32, kernel_size=5, padding="same", use_bias=False
    )(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    channels = int(x.shape[-1])
    attention = GlobalAveragePooling1D()(x)
    attention = Dense(channels // 4, activation="relu")(attention)
    attention = Dense(channels, activation="sigmoid")(attention)
    attention = Reshape((1, channels))(attention)
    x = Multiply()([x, attention])
    x = MaxPooling1D(pool_size=2)(x)

    shortcut = Conv1D(
        64, kernel_size=1, padding="same", use_bias=False
    )(x)
    shortcut = BatchNormalization()(shortcut)

    residual = SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(x)
    residual = BatchNormalization()(residual)
    residual = Activation("relu")(residual)
    residual = SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(residual)
    residual = BatchNormalization()(residual)
    channels = int(residual.shape[-1])
    attention = GlobalAveragePooling1D()(residual)
    attention = Dense(channels // 8, activation="relu")(attention)
    attention = Dense(channels, activation="sigmoid")(attention)
    attention = Reshape((1, channels))(attention)
    residual = Multiply()([residual, attention])
    x = Add()([shortcut, residual])
    x = Activation("relu")(x)

    average_features = GlobalAveragePooling1D()(x)
    maximum_features = GlobalMaxPooling1D()(x)
    x = Concatenate()([average_features, maximum_features])
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    outputs = Dense(6, activation="softmax")(x)
    model = Model(inputs=inputs, outputs=outputs)
    if model.count_params() >= 25_000:
        raise ValueError(
            f"Model has {model.count_params()} parameters; expected fewer than 25,000."
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def training_callbacks(monitor):
    return [
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=5,
        ),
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
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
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

    model_inputs = inputs.astype(input_detail["dtype"])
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

    interpreter.set_tensor(input_detail["index"], model_inputs)
    interpreter.invoke()
    predictions = np.argmax(
        interpreter.get_tensor(output_detail["index"]), axis=1
    )
    return predictions, input_detail["dtype"], output_detail["dtype"]


def save_confusion_matrix(matrix, model_name, normalize=False):
    shown_matrix = matrix.astype(np.float64)
    if normalize:
        row_totals = shown_matrix.sum(axis=1, keepdims=True)
        shown_matrix = np.divide(
            shown_matrix,
            row_totals,
            out=np.zeros_like(shown_matrix),
            where=row_totals != 0,
        )

    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(shown_matrix, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=CLASS_IDS,
        xticklabels=ACTIVITY_NAMES,
        yticks=CLASS_IDS,
        yticklabels=ACTIVITY_NAMES,
        xlabel="Predicted activity",
        ylabel="True activity",
        title=f"{model_name} {'normalized ' if normalize else ''}confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = shown_matrix.max() / 2 if shown_matrix.size else 0
    for row in range(shown_matrix.shape[0]):
        for column in range(shown_matrix.shape[1]):
            value = shown_matrix[row, column]
            annotation = f"{value:.2f}" if normalize else f"{int(value)}"
            axis.text(
                column,
                row,
                annotation,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    figure.tight_layout()
    suffix = "normalized" if normalize else "counts"
    figure.savefig(
        RESULTS_DIR / f"{model_name.lower()}_confusion_matrix_{suffix}.png",
        dpi=180,
    )
    plt.close(figure)


def save_classification_artifacts(
    model_name, matrix, report, report_data
):
    artifact_prefix = f"upgraded_{model_name.lower()}"
    report_path = RESULTS_DIR / f"{artifact_prefix}_classification_report.txt"
    report_label = f"upgraded {model_name}"
    report_path.write_text(
        f"Official UCI HAR test classification report ({report_label})\n\n"
        f"{report.rstrip()}\n",
        encoding="utf-8",
    )
    rows = []
    for activity in ACTIVITY_NAMES:
        activity_scores = report_data[activity]
        rows.append(
            {
                "activity": activity,
                "precision": activity_scores["precision"],
                "recall": activity_scores["recall"],
                "f1_score": activity_scores["f1-score"],
                "support": int(activity_scores["support"]),
            }
        )
    with (RESULTS_DIR / f"{artifact_prefix}_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with (RESULTS_DIR / f"{artifact_prefix}_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["true_activity/predicted_activity", *ACTIVITY_NAMES])
        for activity, row in zip(ACTIVITY_NAMES, matrix):
            writer.writerow([activity, *row.tolist()])

    save_confusion_matrix(matrix, artifact_prefix)
    save_confusion_matrix(matrix, artifact_prefix, normalize=True)


def save_comparison_graphs(
    history, float32_report_data, int8_report_data, float32_size, int8_size
):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = np.arange(1, len(history.history["loss"]) + 1)
    axes[0].plot(epochs, history.history["loss"], label="Training")
    axes[0].plot(epochs, history.history["val_loss"], label="Validation")
    axes[0].set(title="Subject-held-out loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, history.history["accuracy"], label="Training")
    axes[1].plot(epochs, history.history["val_accuracy"], label="Validation")
    axes[1].set(
        title="Subject-held-out accuracy", xlabel="Epoch", ylabel="Accuracy"
    )
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "validation_training_curves.png", dpi=180)
    plt.close(figure)

    metric_names = ("precision", "recall", "f1-score")
    positions = np.arange(len(ACTIVITY_NAMES))
    width = 0.13
    figure, axis = plt.subplots(figsize=(15, 6))
    for model_offset, (model_name, report_data) in enumerate(
        (("float32", float32_report_data), ("int8", int8_report_data))
    ):
        for metric_index, metric_name in enumerate(metric_names):
            offset = (
                model_offset * len(metric_names) + metric_index - 2.5
            ) * width
            values = [report_data[name][metric_name] for name in ACTIVITY_NAMES]
            axis.bar(
                positions + offset,
                values,
                width,
                label=f"{model_name} {metric_name}",
            )
    axis.set(
        xticks=positions,
        xticklabels=ACTIVITY_NAMES,
        ylabel="Score",
        ylim=(0, 1.05),
        title="Official test per-activity metrics",
    )
    plt.setp(axis.get_xticklabels(), rotation=25, ha="right")
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "per_activity_metrics_comparison.png", dpi=180)
    plt.close(figure)

    metric_labels = ("Accuracy", "Macro precision", "Macro recall", "Macro F1")
    overall_scores = []
    for report_data in (float32_report_data, int8_report_data):
        overall_scores.append(
            [
                report_data["accuracy"],
                report_data["macro avg"]["precision"],
                report_data["macro avg"]["recall"],
                report_data["macro avg"]["f1-score"],
            ]
        )
    positions = np.arange(len(metric_labels))
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(positions - 0.18, overall_scores[0], 0.36, label="float32")
    axis.bar(positions + 0.18, overall_scores[1], 0.36, label="int8")
    axis.set(
        xticks=positions,
        xticklabels=metric_labels,
        ylabel="Score",
        ylim=(0, 1.05),
        title="Official test overall metrics",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "overall_metrics_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    model_names = ("float32", "int8")
    sizes_kib = (float32_size / 1024, int8_size / 1024)
    bars = axis.bar(model_names, sizes_kib, color=("#4472C4", "#70AD47"))
    axis.bar_label(bars, fmt="%.1f KiB")
    axis.set(ylabel="Model size (KiB)", title="TFLite model size")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "model_size_comparison.png", dpi=180)
    plt.close(figure)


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
    y_train_one_hot = to_categorical(y_train, num_classes=6)
    y_val_one_hot = to_categorical(y_val, num_classes=6)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = build_model()
    history = model.fit(
        X_train,
        y_train_one_hot,
        validation_data=(X_val, y_val_one_hot),
        epochs=30,
        batch_size=64,
        callbacks=training_callbacks("val_loss"),
        verbose=0,
    )
    val_predictions = np.argmax(model.predict(X_val, verbose=0), axis=1)
    val_scores = f1_score(
        y_val,
        val_predictions,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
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

    if val_scores[5] < 0.99 or np.any(val_scores[:5] <= 0.90):
        print(
            "Validation did not meet the target (LAYING F1 >= 0.99 and "
            "every other activity F1 > 0.90); continuing to compare model "
            "formats."
        )

    X_test = load_windows(TEST_SIGNALS_DIR, "test")
    y_test = np.loadtxt(DATASET_DIR / "test" / "y_test.txt", dtype=int) - 1
    full_scaler = StandardScaler()
    X_full_train = full_scaler.fit_transform(
        X_all.reshape(-1, 9)
    ).reshape(-1, 128, 9)
    X_test = full_scaler.transform(
        X_test.reshape(-1, 9)
    ).reshape(-1, 128, 9)
    y_all_one_hot = to_categorical(y_all, num_classes=6)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    final_model = build_model()
    final_model.fit(
        X_full_train,
        y_all_one_hot,
        epochs=30,
        batch_size=64,
        callbacks=training_callbacks("loss"),
        verbose=0,
    )
    float32_converter = tf.lite.TFLiteConverter.from_keras_model(final_model)
    float32_model_content = float32_converter.convert()
    int8_model_content = convert_to_int8(final_model, X_full_train)
    FLOAT32_MODEL_PATH.write_bytes(float32_model_content)
    INT8_MODEL_PATH.write_bytes(int8_model_content)

    float32_predictions, float32_input_type, float32_output_type = (
        predict_with_tflite(float32_model_content, X_test)
    )
    int8_predictions, int8_input_type, int8_output_type = predict_with_tflite(
        int8_model_content, X_test
    )
    if int8_input_type != np.int8 or int8_output_type != np.int8:
        raise RuntimeError(
            "The int8 TFLite conversion did not produce int8 input and output."
        )

    float32_scores = f1_score(
        y_test,
        float32_predictions,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
    int8_scores = f1_score(
        y_test,
        int8_predictions,
        labels=CLASS_IDS,
        average=None,
        zero_division=0,
    )
    float32_report_data = classification_report(
        y_test,
        float32_predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
        output_dict=True,
    )
    int8_report_data = classification_report(
        y_test,
        int8_predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
        output_dict=True,
    )
    float32_report = classification_report(
        y_test,
        float32_predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
    )
    int8_report = classification_report(
        y_test,
        int8_predictions,
        labels=CLASS_IDS,
        target_names=ACTIVITY_NAMES,
        zero_division=0,
    )
    float32_confusion = confusion_matrix(
        y_test, float32_predictions, labels=CLASS_IDS
    )
    int8_confusion = confusion_matrix(
        y_test, int8_predictions, labels=CLASS_IDS
    )
    float32_size = len(float32_model_content)
    int8_size = len(int8_model_content)
    size_reduction = (1 - int8_size / float32_size) * 100
    save_classification_artifacts(
        "float32",
        float32_confusion,
        float32_report,
        float32_report_data,
    )
    save_classification_artifacts(
        "int8",
        int8_confusion,
        int8_report,
        int8_report_data,
    )
    save_comparison_graphs(
        history,
        float32_report_data,
        int8_report_data,
        float32_size,
        int8_size,
    )
    result_contents = "\n".join(
        [
            "9-channel 1D CNN float32 and int8 results",
            "Input: body acceleration, body gyroscope, and total acceleration",
            "Training: 30 epochs, batch size 64",
            "Loss: categorical cross-entropy, label_smoothing=0.05",
            f"Trainable and non-trainable parameters: {final_model.count_params()}",
            "Output: softmax",
            "Quantization: full integer int8 with representative training data",
            "",
            "TFLite model comparison:",
            (
                f"float32: input={np.dtype(float32_input_type).name}, "
                f"output={np.dtype(float32_output_type).name}, "
                f"size={float32_size / 1024:.1f} KiB "
                f"({FLOAT32_MODEL_PATH.name})"
            ),
            (
                f"int8: input={np.dtype(int8_input_type).name}, "
                f"output={np.dtype(int8_output_type).name}, "
                f"size={int8_size / 1024:.1f} KiB "
                f"({INT8_MODEL_PATH.name})"
            ),
            f"int8 file-size reduction: {size_reduction:.1f}%",
            "",
            "",
            f"Subject-held-out validation report (best epoch {best_epoch}):",
            validation_report.rstrip(),
            "",
            (
                "Official test comparison: "
                f"float32 accuracy={np.mean(float32_predictions == y_test):.4f}, "
                f"macro F1={f1_score(y_test, float32_predictions, average='macro'):.4f}; "
                f"int8 accuracy={np.mean(int8_predictions == y_test):.4f}, "
                f"macro F1={f1_score(y_test, int8_predictions, average='macro'):.4f}"
            ),
            "",
            "Official test float32 classification report:",
            float32_report.rstrip(),
            "",
            "Official test int8 classification report:",
            int8_report.rstrip(),
            "",
            "Official test float32 confusion matrix "
            "(rows=true, columns=predicted):",
            np.array2string(float32_confusion),
            "",
            "Official test int8 confusion matrix "
            "(rows=true, columns=predicted):",
            np.array2string(int8_confusion),
            "",
        ]
    )
    result_path = RESULTS_DIR / "1d_cnn_results.txt"
    result_path.write_text(result_contents, encoding="utf-8")
    (PROJECT_DIR / "1d_cnn_results.txt").write_text(
        result_contents, encoding="utf-8"
    )
    print("\nOfficial test float32 classification report:")
    print(float32_report)
    print("\nOfficial test int8 classification report:")
    print(int8_report)
    print(f"Saved validation, test reports, graphs, and models to {RESULTS_DIR}")
    for model_name, scores in (
        ("float32", float32_scores),
        ("int8", int8_scores),
    ):
        if scores[5] >= 0.99 and np.all(scores[:5] > 0.90):
            print(f"{model_name} target achieved on the official test set.")
        else:
            print(
                f"{model_name} target not achieved on the official test set; "
                "do not claim 99% LAYING F1."
            )


if __name__ == "__main__":
    main()
