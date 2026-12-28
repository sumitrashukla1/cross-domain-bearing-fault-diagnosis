# Cross-Domain Bearing Fault Diagnosis and Degradation Monitoring

*Comparing CWRU-to-IMS transfer with and without frequency-axis normalization*

## Overview

A bearing monitor needs to answer two questions. Which component is failing? When did its condition begin to change?

I trained a convolutional neural network (CNN) on Case Western Reserve University (CWRU) vibration recordings and evaluated it on 983 snapshots from a different test rig. I compared two ways of processing the IMS recordings to investigate how frequency-axis normalization affects the model’s choice of fault class over time.

**Main finding.** Among windows labeled severe, the model assigned **99.09%** to the outer race with normalization and **4.65%** without it. The normalized run also assigned **83.41%** of windows labeled healthy to the outer race. That persistent preference makes a class label alone a poor warning signal.

![Outer-race assignment shares with and without frequency normalization for three IMS stages](figures/outer-race-share.png)

*Each percentage describes how often the model selected a class. The stage labels group windows by the experiment’s estimated condition. They do not establish the true fault type of each window.*

## Key contributions

- **Signal processing.** Compared envelope spectra with and without frequency-axis remapping based on the sampling rates of the two datasets.
- **Fault classification.** Represented each bearing condition by the mean of its 256-dimensional CNN feature vectors, known as a class prototype.
- **Cross-machine evaluation.** Tracked the distance from each IMS snapshot to all four CWRU prototypes without calibrating the model on IMS.
- **Degradation monitoring.** Compared changes in the outer-race score against both the nearest competing class and the healthy reference.
- **Alarm analysis.** Examined why a persistent preference for one fault class can trigger an alarm at the start of a recording.

## Technologies

**Python** · PyTorch · NumPy · SciPy · scikit-learn · pandas · Matplotlib

[Workflow](#workflow) · [Results](#results) · [Fault evidence](#fault-evidence) · [Validation](#validation)

## Workflow

```mermaid
flowchart TD
    A["CWRU labeled vibration windows"] --> B["Train CNN on envelope spectra"]
    B --> C["Compute four class prototypes"]
    B --> D["Freeze CNN weights"]
    E["IMS snapshots in time order"] --> F["Prepare spectra with or without remapping"]
    F --> G["Extract one embedding per snapshot"]
    D --> G
    C --> H["Compute four Euclidean distances"]
    G --> H
    H --> I["Track nearest class and distance margins"]
```

- **Training data.** I used 3 hp drive-end recordings from the [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter). The four classes were healthy, ball fault, inner-race fault and outer-race fault.
- **Transfer evaluation.** I analyzed 983 available snapshots from one channel of [NASA IMS Bearings](https://data.nasa.gov/dataset/ims-bearings), Set 2. The model used no IMS calibration or stage labels. The reported failure at the end of the run does not establish a fault label for every earlier snapshot.
- **Signal processing.** The remapped run used the sampling-rate ratio of 20 kHz to 12 kHz to adjust the IMS frequency axis. Here, frequency normalization refers only to this sampling-rate adjustment. It leaves differences in shaft speed and bearing geometry uncorrected.
- **Classification.** Each prototype is the mean 256-dimensional CNN embedding for one CWRU training class. The closest prototype determines the predicted class.

## Results

### Window-level assignments

Each run contains 11,796 windows from 983 snapshots. The table shows the closest CWRU prototype for each window, summarized by IMS stage.

| IMS stage | Windows per run | Outer race with normalization | Outer race without normalization | Inner race without normalization |
|---|---:|---:|---:|---:|
| Healthy | 6,348 | 5,295 (83.41%) | 23 (0.36%) | 6,325 (99.64%) |
| Early | 2,052 | 1,899 (92.54%) | 0 (0.00%) | 2,052 (100%) |
| Severe | 3,396 | 3,365 (99.09%) | 158 (4.65%) | 3,214 (94.64%) |

With normalization, the ball prototype won the remaining windows. Without normalization, the model assigned 24 severe-stage windows to healthy. [All class counts, percentages and mean distances](results/window-summary.csv)

### Mean Euclidean distance to each prototype

| Normalization | IMS stage | Healthy | Ball | Inner race | Outer race |
|---|---|---:|---:|---:|---:|
| With | Healthy | 10.35 | 4.63 | 8.89 | **2.91** |
| With | Early | 11.02 | 5.13 | 8.95 | **2.39** |
| With | Severe | 12.90 | 6.90 | 10.09 | **2.94** |
| Without | Healthy | 15.34 | 11.88 | **8.80** | 10.45 |
| Without | Early | 26.10 | 23.67 | **19.76** | 22.35 |
| Without | Severe | 50.17 | 47.20 | **43.81** | 45.03 |

**Why did outer-race assignments rise?** With normalization, the mean distance to outer race was almost identical in the healthy and severe groups (2.91 and 2.94). Meanwhile, the mean distance to the closest competitor, ball, rose from 4.63 to 6.90. The gap widened even though severe windows were no closer to the outer-race prototype on average. Without normalization, all four mean distances increased across stages and inner race remained closest on average.

### File-level predictions

I averaged the 12 window embeddings in each snapshot before measuring distances. This produces one prediction per file. With normalization, all 983 file embeddings were closest to outer race even though some individual windows favored ball. The table summarizes the raw file predictions before smoothing.

| IMS preprocessing | First 100 snapshots | Last 100 snapshots | Final prediction |
|---|---|---|---|
| With remapping | 100% outer race | 100% outer race | Outer race |
| Without remapping | 98% inner race, 2% outer race | 69% inner race, 29% outer race, 2% healthy | Healthy |

**What changed?** The two runs favored different fault classes. The saved results do not establish that both runs used identical model weights, so the comparison cannot isolate the effect of remapping.

## Fault evidence

### How the distances evolved

| With normalization | Without normalization |
|---|---|
| [![Outer distance falls as healthy distance rises](figures/distance-with.webp)](figures/distance-with.webp) | [![All four distances rise together after the early plateau](figures/distance-without.webp)](figures/distance-without.webp) |

*Select a plot to enlarge it. The vertical scales differ. Compare the shape and ordering of the curves within each run.*

Around files 550–570, the normalized outer-race distance fell while the healthy distance rose. In the other run, all four distances rose together. Both runs registered a change, but they favored different fault classes.

### What changed around files 550–570?

![Outer-race evidence rises above its early plateau around files 550–570 and peaks near file 710. The lower panel compares each fault with the healthy prototype.](figures/ims-evidence.webp)

*With normalization. IMS snapshots in chronological order. Each curve uses a centered 25-file average of the distances. The scores are distance differences, so a larger value means greater separation from the reference class.*

**Upper panel.** For each class, I subtracted its distance from the distance to its closest competitor. The outer-race score stayed near 2.0 for roughly the first 530 files. A sustained rise was visible around files 550–570, and the score reached about 4.6 near file 710. It fluctuated above the early level afterward. The ball and outer-race curves mirror each other because each was the other’s closest competitor.

**Lower panel.** I subtracted each fault distance from the healthy distance. The outer-race margin rose from about 7.8 to 10.6. The inner-race margin also rose, while the ball margin changed little. Because all three curves share the healthy reference, some of the increase may reflect a broader change in vibration.

The transition is consistent with developing damage. The values and file ranges are visual estimates from this run. The plot alone cannot establish when physical damage began or how severe it was.

### What happened without normalization?

![Inner-race evidence remains positive for most files while outer-race evidence falls around the transition](figures/evidence-without.webp)

In the upper panel, the inner-race lead widened around the transition. The outer-race score dropped further below zero. In the lower panel, outer race still beat healthy for most of the run. A two-class alarm would miss that inner race was usually closer than either.

### How the two race faults compare

To compare the two race faults, I calculated a margin from the raw file-level distances.

`M = (inner-race distance − outer-race distance) / (inner-race distance + outer-race distance)`

A positive margin means the outer-race prototype is closer than the inner-race prototype. A healthy or ball-fault prototype can still win the four-class decision.

| IMS preprocessing | Median margin, first 100 | Median margin, last 100 |
|---|---:|---:|
| With remapping | +0.409 | +0.406 |
| Without remapping | −0.050 | −0.008 |

The remapped medians were nearly identical. This measure compares outer race with inner race and divides by the sum of their distances. The normalized evidence plot compares outer race with its nearest competitor (ball) or with healthy, using unscaled differences. Those gaps can widen even when the relative separation between the two race faults stays similar.

### Why the analysis marked file 0

The alarm rule required the outer-race prototype to be closer than healthy for 10 consecutive files. The first qualifying sequence began at index 0. Its start could only be confirmed after observing at least 10 files. The centered 25-file average also uses up to 12 future snapshots.

**File 0 marks the beginning of the qualifying sequence.** A constant outer-race predictor would reproduce the entire remapped class sequence. Establishing physical onset requires independent evidence of damage.

## Validation

The comparison covers one IMS run and one channel. Both numerical exports report four 256-dimensional prototypes with identical norms to four decimal places. Matching norms alone cannot verify identical weights. The run labels follow the experiment records because some plot titles repeat the same warping label across both conditions. The dimensionality follows the numerical arrays rather than the inconsistent 128-D visualization caption.

A separate CWRU training run achieved **98.38% nearest-prototype accuracy** on held-out CWRU windows. The random 70/20/10 split followed windowing with 50% overlap, so adjacent windows in different splits could share samples. This limits what the score tells us about performance on unseen recordings.

To test whether remapping improves transfer, I would take three steps.

1. Split CWRU by recording before windowing. Score identical IMS snapshots twice with one frozen checkpoint, changing only the frequency-axis mapping.
2. Compare against a constant outer-race predictor and evaluate the other bearings from the same IMS run for false alarms.
3. Use past and current snapshots only for alarm decisions. Check whether outer-race fault frequency peaks and their harmonics strengthen around files 550–570 and whether the same change appears on other bearings.

---

**Repository scope.** This portfolio presents experimental results. The implementation, trained weights and raw recordings remain private.

**Credits.** Case Western Reserve University provided the source data. The University of Cincinnati IMS Center provided the run-to-failure data distributed by NASA. The class-mean approach draws on Snell, Swersky and Zemel, *Prototypical Networks for Few-shot Learning* (2017).
