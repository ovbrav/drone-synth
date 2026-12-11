# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/full_synth_v2.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 94.8% | Of the boxes it draws, this share are real drones |
| Recall | 92.5% | Of the real drones, this share get found |
| mAP50 | 95.8% | Benchmark score averaged over all thresholds |
| mAP50-95 | 67.0% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 91.0% | 94.2% | 92.5% | 809 | 500 |
| 0.25 | 94.8% | 92.5% | 93.7% | 433 | 648 |
| 0.4 | 96.8% | 90.0% | 93.3% | 255 | 862 |
| 0.5 | 97.7% | 87.3% | 92.2% | 177 | 1093 |
| 0.6 | 98.4% | 83.0% | 90.1% | 114 | 1463 |
| 0.75 | 99.4% | 66.1% | 79.4% | 37 | 2920 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 90.9% |
| Medium | 2741 | 91.8% |
| Large (over 96x96 px) | 3835 | 93.9% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 94.7%, recall 92.3%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 7.2% |
| 0.25 | 4.1% |
| 0.4 | 2.5% |
| 0.5 | 1.9% |
| 0.6 | 1.6% |
| 0.75 | 0.6% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 4.9% |
| bird | 350 | 5.4% |
| kite | 350 | 2.0% |
