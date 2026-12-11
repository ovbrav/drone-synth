# Evaluation results

Model `/Users/ai/Projects/drone-synth/models/low_real_synth_v2.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 88.3% | Of the boxes it draws, this share are real drones |
| Recall | 77.6% | Of the real drones, this share get found |
| mAP50 | 83.9% | Benchmark score averaged over all thresholds |
| mAP50-95 | 50.0% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 79.2% | 82.4% | 80.8% | 1866 | 1516 |
| 0.25 | 88.3% | 77.6% | 82.6% | 890 | 1928 |
| 0.4 | 92.5% | 72.8% | 81.5% | 509 | 2349 |
| 0.5 | 94.3% | 68.1% | 79.1% | 353 | 2751 |
| 0.6 | 96.3% | 60.8% | 74.5% | 203 | 3384 |
| 0.75 | 98.4% | 42.3% | 59.1% | 59 | 4980 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 81.5% |
| Medium | 2741 | 76.4% |
| Large (over 96x96 px) | 3835 | 76.4% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 88.0%, recall 77.3%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 21.1% |
| 0.25 | 10.9% |
| 0.4 | 6.6% |
| 0.5 | 5.1% |
| 0.6 | 3.1% |
| 0.75 | 1.1% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 14.9% |
| bird | 350 | 8.3% |
| kite | 350 | 9.7% |
