# Sign Language Recognition Training Report

## Dataset

- Samples: 555
- Classes: 51
- Split: {'train': 379, 'val': 88, 'test': 88}
- Tensor: `(30, 258)` float32, finite
- Duplicate groups: 7

## Architecture and training

BiLSTM (256/128, bidirectional), multi-head self-attention, GELU MLP and a 51-class output. AdamW, CosineAnnealingLR, gradient clipping, CUDA mixed precision when available, TensorBoard, checkpoint-per-epoch and early stopping were enabled.

## Test results

- Accuracy: 0.1839
- Top-5 accuracy: 0.6897
- Precision: 0.1644
- Recall: 0.1839
- F1: 0.1629

## Deployment benchmark

- FP32 ONNX: 7.87 MiB, 1.12 ms, 895.3 FPS
- INT8 ONNX: 2.02 MiB, 0.73 ms, 1372.3 FPS
- PyTorch/ONNX maximum error: 1.4305115e-06

## Error analysis

- Worst signs: {'all': 0.0, 'bed': 0.0, 'before': 0.0, 'black': 0.0, 'blue': 0.0, 'book': 0.0, 'clothes': 0.0, 'computer': 0.0, 'cool': 0.0, 'deaf': 0.0}
- Best signs: {'table': 1.0, 'kiss': 1.0, 'hat': 1.0, 'chair': 1.0, 'can': 1.0, 'year': 0.5, 'woman': 0.5, 'walk': 0.5, 'thin': 0.5, 'no': 0.5}
- Most confused pairs: [{'true': 'computer', 'predicted': 'table', 'count': 2}, {'true': 'drink', 'predicted': 'deaf', 'count': 2}, {'true': 'language', 'predicted': 'what', 'count': 2}, {'true': 'yes', 'predicted': 'no', 'count': 2}, {'true': 'go', 'predicted': 'chair', 'count': 1}, {'true': 'thanksgiving', 'predicted': 'hot', 'count': 1}, {'true': 'who', 'predicted': 'wrong', 'count': 1}, {'true': 'no', 'predicted': 'like', 'count': 1}, {'true': 'woman', 'predicted': 'hot', 'count': 1}, {'true': 'black', 'predicted': 'cousin', 'count': 1}]

## Artifacts and recommendations

See `training_curves.png`, `confusion_matrix.png`, `classification_report.txt`, and the JSON metric files in this directory. With only roughly eleven samples per class, additional signer diversity and class-balanced data are the highest-value next improvements; use the INT8 model only if its measured accuracy is revalidated on representative browser hardware.
