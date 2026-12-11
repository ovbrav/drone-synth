# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/synth_only.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 56.9% | Of the boxes it draws, this share are real drones |
| Recall | 39.6% | Of the real drones, this share get found |
| mAP50 | 38.2% | Benchmark score averaged over all thresholds |
| mAP50-95 | 23.1% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 31.4% | 42.3% | 36.1% | 7975 | 4975 |
| 0.25 | 56.9% | 39.6% | 46.7% | 2584 | 5212 |
| 0.4 | 72.3% | 36.6% | 48.6% | 1213 | 5467 |
| 0.5 | 80.5% | 34.7% | 48.5% | 723 | 5635 |
| 0.6 | 87.3% | 31.7% | 46.5% | 396 | 5895 |
| 0.75 | 94.2% | 22.8% | 36.8% | 121 | 6658 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 75.5% |
| Medium | 2741 | 59.4% |
| Large (over 96x96 px) | 3835 | 6.2% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 55.7%, recall 38.3%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 73.8% |
| 0.25 | 43.1% |
| 0.4 | 28.9% |
| 0.5 | 21.1% |
| 0.6 | 13.7% |
| 0.75 | 5.9% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 41.7% |
| bird | 350 | 29.4% |
| kite | 350 | 58.3% |
