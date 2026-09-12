# HQ-MedVision: Multi-Model Benchmark Comparison

Evaluated on Real Sartaj Bhuvaji Brain Tumor MRI Dataset (489 test samples).

| Model                            | Type                       |   Parameters |   Accuracy (%) |   Sensitivity (%) |   Specificity (%) |   F1-Score |   ROC-AUC |   Train Time (s) |
|:---------------------------------|:---------------------------|-------------:|---------------:|------------------:|------------------:|-----------:|----------:|-----------------:|
| Custom Data Re-Uploading QNN     | Custom QML (Perez-Salinas) |        32014 |        85.4806 |           90.796  |           60.9195 |   0.911361 |  0.897267 |              0   |
| Custom Hierarchical QCNN         | Custom QML (Cong et al.)   |        31918 |        82.2086 |          100      |            0      |   0.902357 |  0.5      |              0   |
| Hybrid QNN (Strongly Entangling) | Variational PQC            |        31918 |        72.8016 |           72.8856 |           72.4138 |   0.815021 |  0.786184 |              0   |
| Classical CNN Baseline           | Pure Classical Deep Net    |        32050 |        83.4356 |           84.3284 |           79.3103 |   0.893281 |  0.860868 |              0   |
| Quantum Kernel SVM (QSVM)        | Fidelity RKHS Kernel       |          150 |        84      |          100      |            0      |   0.913043 |  0.752976 |             72.3 |
