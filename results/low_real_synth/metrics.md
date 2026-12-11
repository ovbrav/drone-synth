# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/low_real_synth.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 87.8% | Of the boxes it draws, this share are real drones |
| Recall | 78.6% | Of the real drones, this share get found |
| mAP50 | 84.5% | Benchmark score averaged over all thresholds |
| mAP50-95 | 50.4% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 77.1% | 83.2% | 80.0% | 2135 | 1452 |
| 0.25 | 87.8% | 78.6% | 82.9% | 941 | 1849 |
| 0.4 | 92.8% | 72.2% | 81.2% | 480 | 2403 |
| 0.5 | 94.7% | 67.2% | 78.6% | 324 | 2833 |
| 0.6 | 96.3% | 59.8% | 73.8% | 197 | 3470 |
| 0.75 | 98.2% | 41.0% | 57.8% | 65 | 5091 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 80.6% |
| Medium | 2741 | 78.3% |
| Large (over 96x96 px) | 3835 | 77.7% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 87.6%, recall 78.1%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 21.1% |
| 0.25 | 12.1% |
| 0.4 | 8.3% |
| 0.5 | 6.8% |
| 0.6 | 4.7% |
| 0.75 | 2.1% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 17.1% |
| bird | 350 | 11.4% |
| kite | 350 | 7.7% |
