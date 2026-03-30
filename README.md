## Requirements

- Python 3.10.11

## Installation

Installing the required dependencies:

```bash
pip install -r requirements.txt
```

## Description

This project introduces a new repetition-level exercise and validity classifier for common calisthenics exercises runs on MediaPipe and uses a computationally inexpensive Temporal Convolutional Network. Due to the growing popularity of calisthenics exercises at home, there is a need for repetition-level grading to prevent injury. The proposed method is to take 12 significant joints from the MediaPipe Pose and derivate joint and trunk angles to train a robust TCN. The results show that this is possible, and that you can accurately identify bad form and insufficient depth in exercise repetitions. 

## Capabilities

The TCN model is currently designed and trained to classify the specific exercise (lunges, pushups, or squats) as well as the validity of the repetition: (valid-repetition, partial-repetition, or bad-form).

## Disclaimer

The calisthenics training data was collected from a non-professional individual performing each exercise. Thus, there may be discrepancies in how the model determines the validity of the exercises compared to professional form. 
