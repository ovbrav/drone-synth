# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/synth_only_v2.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 64.3% | Of the boxes it draws, this share are real drones |
| Recall | 37.7% | Of the real drones, this share get found |
| mAP50 | 37.4% | Benchmark score averaged over all thresholds |
| mAP50-95 | 22.6% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 39.4% | 40.8% | 40.1% | 5421 | 5107 |
| 0.25 | 64.3% | 37.7% | 47.5% | 1806 | 5376 |
| 0.4 | 78.2% | 34.9% | 48.3% | 840 | 5612 |
| 0.5 | 84.2% | 32.8% | 47.2% | 532 | 5799 |
| 0.6 | 88.9% | 29.7% | 44.6% | 319 | 6062 |
| 0.75 | 94.5% | 21.1% | 34.4% | 106 | 6811 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 72.8% |
| Medium | 2741 | 54.0% |
| Large (over 96x96 px) | 3835 | 7.3% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 63.4%, recall 36.3%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 71.1% |
| 0.25 | 45.8% |
| 0.4 | 30.2% |
| 0.5 | 22.8% |
| 0.6 | 16.5% |
| 0.75 | 6.9% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 40.6% |
| bird | 350 | 31.7% |
| kite | 350 | 65.1% |
