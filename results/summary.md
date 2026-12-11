| Model | Precision | Recall | Small-drone recall | mAP50 | mAP50-95 | False alarms @0.25 | @0.5 | Airplanes | Birds |
|---|---|---|---|---|---|---|---|---|---|
| v2 (shipped) | 95.1% | 90.1% | 89.9% | 94.7% | 63.6% | 18.8% | 8.9% | 30.6% | 15.4% |
| Synthetic only (0 real) | 56.9% | 39.6% | 75.5% | 38.2% | 23.1% | 43.1% | 21.1% | 41.7% | 29.4% |
| Synthetic only (kites + label fix) | 64.3% | 37.7% | 72.8% | 37.4% | 22.6% | 45.8% | 22.8% | 40.6% | 31.7% |
| 1,000 real | 89.1% | 83.9% | 86.6% | 88.3% | 53.6% | 21.2% | 11.9% | 28.9% | 21.1% |
| 1,000 real + 5,000 synthetic | 87.8% | 78.6% | 80.6% | 84.5% | 50.4% | 12.1% | 6.8% | 17.1% | 11.4% |
| 1,000 real + 5,000 synthetic (kites + label fix) | 88.3% | 77.6% | 81.5% | 83.9% | 50.0% | 10.9% | 5.1% | 14.9% | 8.3% |
| v2 + 10 more epochs (control) | 95.5% | 92.8% | 91.7% | 95.8% | 67.3% | 4.5% | 2.3% | 4.3% | 7.7% |
| v2 + 10 epochs with synthetic | 95.0% | 92.7% | 91.4% | 95.8% | 67.2% | 3.7% | 2.1% | 5.4% | 5.1% |
| v2 + 10 epochs with synthetic (kites + label fix) | 94.8% | 92.5% | 90.9% | 95.8% | 67.0% | 4.1% | 1.9% | 4.9% | 5.4% |

All scores on the same real held-out test set (Seraphim test split) and the same 1,050 drone-free COCO photos; precision/recall at confidence 0.25. Synthetic images are only ever used for training.
