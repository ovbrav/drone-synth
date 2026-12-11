# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/full_synth.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 95.0% | Of the boxes it draws, this share are real drones |
| Recall | 92.7% | Of the real drones, this share get found |
| mAP50 | 95.8% | Benchmark score averaged over all thresholds |
| mAP50-95 | 67.2% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 90.2% | 94.3% | 92.2% | 888 | 493 |
| 0.25 | 95.0% | 92.7% | 93.8% | 416 | 633 |
| 0.4 | 96.8% | 90.2% | 93.4% | 260 | 847 |
| 0.5 | 97.5% | 87.5% | 92.2% | 193 | 1081 |
| 0.6 | 98.1% | 83.3% | 90.1% | 136 | 1437 |
| 0.75 | 99.3% | 67.1% | 80.1% | 42 | 2835 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 91.4% |
| Medium | 2741 | 92.1% |
| Large (over 96x96 px) | 3835 | 93.7% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 95.0%, recall 92.5%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 7.6% |
| 0.25 | 3.7% |
| 0.4 | 2.6% |
| 0.5 | 2.1% |
| 0.6 | 1.1% |
| 0.75 | 0.2% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 5.4% |
| bird | 350 | 5.1% |
| kite | 350 | 0.6% |
