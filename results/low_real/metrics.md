# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/low_real.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 89.1% | Of the boxes it draws, this share are real drones |
| Recall | 83.9% | Of the real drones, this share get found |
| mAP50 | 88.3% | Benchmark score averaged over all thresholds |
| mAP50-95 | 53.6% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 80.6% | 87.2% | 83.8% | 1810 | 1105 |
| 0.25 | 89.1% | 83.9% | 86.4% | 888 | 1387 |
| 0.4 | 92.7% | 80.8% | 86.3% | 546 | 1661 |
| 0.5 | 94.7% | 77.6% | 85.3% | 376 | 1934 |
| 0.6 | 96.2% | 72.7% | 82.8% | 249 | 2353 |
| 0.75 | 98.2% | 53.4% | 69.2% | 84 | 4016 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 86.6% |
| Medium | 2741 | 82.7% |
| Large (over 96x96 px) | 3835 | 83.4% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 88.8%, recall 83.5%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 31.2% |
| 0.25 | 21.2% |
| 0.4 | 14.4% |
| 0.5 | 11.9% |
| 0.6 | 8.9% |
| 0.75 | 3.7% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 28.9% |
| bird | 350 | 21.1% |
| kite | 350 | 13.7% |
