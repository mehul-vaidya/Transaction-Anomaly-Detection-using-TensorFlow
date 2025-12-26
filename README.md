# Transaction Anomaly Detection using TensorFlow

## Overview
This project implements an end-to-end unsupervised deep learning system to detect anomalous financial transactions. It uses an Autoencoder neural network trained on normal transaction patterns and identifies anomalies based on reconstruction error.

even though there is label column in dataset, it is still unsupervised because we are not using this column in training
training is done on normal data and testing is done on full data (normal +anamoly)

## Problem Statement
In financial systems, labeled fraud data is scarce and imbalanced. This project addresses the problem by using unsupervised learning to detect abnormal transactions without relying on labeled data.

## Approach
- Data preprocessing using standard scaling
- Autoencoder-based neural network for feature reconstruction
- Anomaly detection using reconstruction error thresholding
- Model evaluation using ROC-AUC (when labels are available)

## Model Architecture
- Input Layer: Transaction feature vector
- Encoder: Dense (32) → Dense (16)
- Decoder: Dense (32) → Dense (Input Dimension)
- Loss Function: Mean Squared Error (MSE)
- Optimizer: Adam

## Workflow
1. Load and preprocess transaction data
2. Train Autoencoder on normal transaction patterns
3. Compute reconstruction error on unseen data
4. Classify transactions as normal or anomalous using percentile-based threshold
5. Visualize anomaly distribution and save trained model

## Results
- Successfully identifies abnormal transactions using high reconstruction error
- Threshold-based detection enables flexible sensitivity tuning
- Suitable for real-world BFSI anomaly detection scenarios

## Tech Stack
- TensorFlow / Keras
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib


## Future Improvements
- Feature-wise reconstruction error analysis for explainability
- Real-time inference API using FastAPI
- Integration with streaming data pipelines (Kafka)

## Use Case
Applicable to fraud detection, risk monitoring, and anomaly detection in financial transaction systems.

#results
“The model prioritizes recall for anomalies, achieving 100% detection with acceptable false positives, 
which is ideal for financial risk and fraud detection systems.”

![img.png](img.png)
![img_1.png](img_1.png)

Class Labels

0 = Normal transaction

1 = Anomalous transaction

Support = number of actual samples in each class.

Row: Class 0 (Normal Transactions)

Support: 900
→ There are 900 normal transactions in the test set.

Precision: 1.00
→ Out of all transactions predicted as normal, 100% were actually normal
→ No anomaly was wrongly marked as normal.

Recall: 0.95
→ The model correctly identified 95% of all normal transactions
→ ~5% normal transactions were incorrectly flagged as anomalies.

F1-score: 0.97
→ Harmonic mean of precision and recall
→ Indicates very strong overall performance on normal data.

Row: Class 1 (Anomalous Transactions)

Support: 100
→ There are 100 anomalous transactions.

Precision: 0.69
→ Out of all transactions flagged as anomalies, 69% were truly anomalous
→ ~31% were false alarms (acceptable in fraud detection).

Recall: 1.00
→ The model detected 100% of anomalies
→ No anomalous transaction was missed (critical in BFSI).

F1-score: 0.82
→ Balanced score reflecting perfect recall with moderate precision.

Accuracy

Accuracy: 0.95
→ Overall, 95% of all transactions were classified correctly
→ Can be misleading alone due to class imbalance, so other metrics matter more.

Macro Average

Precision: 0.84
→ Average precision across classes, treating both equally.

Recall: 0.97
→ Average recall across classes — very high.

F1-score: 0.90
→ Balanced performance across both normal and anomaly classes.

Weighted Average

Precision: 0.97
→ Precision weighted by class size (normal dominates).

Recall: 0.95
→ Overall recall accounting for class imbalance.

F1-score: 0.96
→ Strong overall performance weighted by real data distribution.

ROC-AUC: 1.0

→ Perfect separation between normal and anomalous transactions
→ Reconstruction error cleanly distinguishes the two classes
→ Indicates excellent anomaly scoring capability, not just classification.
