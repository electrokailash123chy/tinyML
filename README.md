# TinyML UCI-HAR Activity Recognition

This project trains a compact 1D convolutional neural network on the 9-axis
inertial-signal version of the UCI Human Activity Recognition (UCI-HAR) dataset.
It evaluates a float32 model and a fully integer-quantized int8 TensorFlow Lite
model, with particular attention to distinguishing **SITTING** from
**STANDING** while keeping the network small enough for TinyML deployment.

## Dataset and input

The training script expects the extracted UCI-HAR dataset at
`UCI HAR Dataset/`, with the official `train/` and `test/` directories and
their `Inertial Signals/` subdirectories. Each example is a window of 128
time steps with 9 channels:

1. `body_acc_x`
2. `body_acc_y`
3. `body_acc_z`
4. `body_gyro_x`
5. `body_gyro_y`
6. `body_gyro_z`
7. `total_acc_x`
8. `total_acc_y`
9. `total_acc_z`

The model input shape is `(128, 9)`. Labels are converted from the dataset's
1-based activity IDs to zero-based IDs and one-hot encoded for categorical
cross-entropy. The class order used by training, reports, and confusion
matrices is:

| ID | Activity |
|---:|---|
| 0 | WALKING |
| 1 | WALKING_UPSTAIRS |
| 2 | WALKING_DOWNSTAIRS |
| 3 | SITTING |
| 4 | STANDING |
| 5 | LAYING |

Each sensor channel is standardized independently with `StandardScaler`.
For subject-held-out validation, `GroupShuffleSplit` reserves 20% of the
training windows by subject (`random_state=42`); the scaler is fitted on the
training fold and applied to the validation fold. For the final model, the
scaler is fitted on all official training windows and then applied to the
official test windows. The official test set contains 2,947 windows.

## Model architecture

The implementation is in [`laying_target_experiment.py`](./laying_target_experiment.py),
in `build_model()`.

1. **Convolution and channel attention:** `Conv1D(32, kernel_size=5,
   padding="same", use_bias=False)`, batch normalization, ReLU, then a
   squeeze-and-excitation (SE) block with reduction ratio 4 and max pooling
   by 2.
2. **Residual feature block:** A projection shortcut made with a 1x1 Conv1D
   and batch normalization is added to a path containing two
   `SeparableConv1D(64, kernel_size=3, padding="same", use_bias=False)`
   layers. The separable convolutions use batch normalization; the first is
   followed by ReLU. The residual path has an SE block with reduction ratio 8,
   and the summed output is passed through ReLU.
3. **Feature aggregation:** Global average pooling and global max pooling
   outputs are concatenated. Average pooling retains persistent signal
   characteristics such as gravity tilt; max pooling captures strong
   transient motion responses.
4. **Classifier:** Dropout (0.4), Dense(64, ReLU), and Dense(6, softmax).

The built model has **21,110 total parameters**, below the 25,000-parameter
limit. `build_model()` checks this limit when it constructs the network.

## Training

The script uses a fixed random seed of 42, batch size 64, and a maximum of
30 epochs. It compiles the model with:

- Adam, learning rate `1e-3`
- Categorical cross-entropy, label smoothing `0.05`
- Accuracy metric

Both training runs use `ReduceLROnPlateau(factor=0.5, patience=5)` and
`EarlyStopping(patience=12, restore_best_weights=True)`. The subject-held-out
run monitors `val_loss`; the final fit on all official training windows
monitors training `loss`. Validation and official test data remain separate:
the official test set is used for final reporting, not model selection.

## TensorFlow Lite conversion

The final model is exported as float32 and as a fully integer-quantized int8
TensorFlow Lite model. The int8 converter:

- Uses the first 200 (or fewer, if unavailable) standardized training windows
  as representative calibration data.
- Restricts supported operations to `TFLITE_BUILTINS_INT8`.
- Requests int8 model inputs and outputs.
- Checks the resulting input and output types before completing evaluation.

The generated upgraded int8 model was verified to accept int8 input with shape
`(1, 128, 9)` and produce int8 output with shape `(1, 6)`. Evaluation applies
the interpreter's input scale and zero point before inference.

## Results

The following are official UCI-HAR test-set results. The baseline columns are
the existing reports; the upgraded columns are from the residual SE model.
Per-class F1 and report-level accuracy are rounded to two decimals in the
classification reports.

| Metric | Baseline float32 | Upgraded float32 | Baseline int8 | Upgraded int8 |
|---|---:|---:|---:|---:|
| Accuracy | 0.93 | 0.95 | 0.93 | 0.94 |
| Macro F1 | 0.93 | 0.95 | 0.94 | 0.94 |
| SITTING F1 | 0.82 | 0.86 | 0.83 | 0.85 |
| STANDING F1 | 0.84 | 0.89 | 0.85 | 0.89 |

The upgraded float32 model achieved exact accuracy **0.9467** and macro F1
**0.9469**. The upgraded int8 model achieved exact accuracy **0.9444** and
macro F1 **0.9445**. The upgraded int8 TFLite file is approximately **49.5
KiB**, compared with **95.4 KiB** for the current float32 TFLite export, a
48.1% file-size reduction.

These are results from the current seeded training run; they are empirical
measurements, not a guarantee of identical metrics across TensorFlow versions,
hardware, or changes to the dataset and training process.

## Generated files

All model and evaluation outputs are saved under `final_results/`.

### Upgraded reports and metrics

- `upgraded_float32_classification_report.txt` — upgraded float32 classification
  report.
- `upgraded_int8_classification_report.txt` — upgraded int8 classification
  report.
- `upgraded_float32_class_metrics.csv` and `upgraded_int8_class_metrics.csv` —
  per-class precision, recall, F1, and support.
- `upgraded_float32_confusion_matrix.csv` and
  `upgraded_int8_confusion_matrix.csv` — count matrices, with true classes as
  rows and predicted classes as columns.
- `upgraded_float32_confusion_matrix_counts.png` and
  `upgraded_int8_confusion_matrix_counts.png` — count visualizations.
- `upgraded_float32_confusion_matrix_normalized.png` and
  `upgraded_int8_confusion_matrix_normalized.png` — row-normalized
  visualizations.

The original `float32_classification_report.txt` and
`int8_classification_report.txt` are retained as baseline reports.

### Models and summary

- `har_9axis_1dcnn_float32.tflite` — float32 export of the upgraded model.
- `har_9axis_1dcnn_upgraded_int8.tflite` — upgraded full-integer int8 export.
- `1d_cnn_results.txt` — training, model-size, validation, and test summary;
  a copy is also written at the project root.
- `validation_training_curves.png`, `per_activity_metrics_comparison.png`,
  `overall_metrics_comparison.png`, and `model_size_comparison.png` — training
  and model-comparison plots.

The existing baseline int8 model and its other non-upgraded artifacts retain
their original filenames.

## Run the training and evaluation pipeline

Install the runtime dependencies if they are not already available:

```powershell
python -m pip install tensorflow numpy scikit-learn matplotlib
```

From the project root, run:

```powershell
python laying_target_experiment.py
```

The dataset must already be extracted into `UCI HAR Dataset/`. The script
trains the validation model, fits the final model, exports the float32 and
upgraded int8 TFLite models, evaluates both on the official test set, and
writes the reports and comparison artifacts.
