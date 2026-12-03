# student-performance-regression

Prediction of a student's academic performance index with a neural network regression model built with TensorFlow/Keras, including exploratory data analysis and evaluation.

## Dataset

[Student Performance (Multiple Linear Regression)](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression) from Kaggle: 10,000 synthetic student records.

| Feature | Description |
| --- | --- |
| `Hours Studied` | Total hours spent studying. |
| `Previous Scores` | Scores obtained in previous tests. |
| `Extracurricular Activities` | Whether the student takes part in extracurricular activities (Yes/No). |
| `Sleep Hours` | Average hours of sleep per day. |
| `Sample Question Papers Practiced` | Number of practice exams completed. |
| `Performance Index` | **Target**: overall performance, from 10 to 100. |

The dataset is not included in this repository. Download `Student_Performance.csv` from Kaggle and place it next to the notebook.

## Notebook contents

`student_performance_regression.ipynb` covers:

1. **Exploratory data analysis**: histograms, boxplots, correlation matrix and scatter plots against the target. There are no missing values or outliers; `Previous Scores` (ρ = 0.92) and `Hours Studied` (ρ = 0.37) are the strongest predictors.
2. **Preprocessing**: label encoding of the categorical feature, an 80/20 train/test split stratified by `Extracurricular Activities`, and standardization.
3. **Model**: a fully connected network `Dense(32, relu) → Dense(16, relu) → Dense(1)` trained with Adam and MSE loss for 25 epochs.
4. **Evaluation**: training curves, test metrics and a predicted-vs-actual plot.

## Results

| Metric | Test set |
| --- | --- |
| MAE | 1.69 |
| RMSE | 2.13 |
| R² | 0.99 |

The predictions lie close to the ideal diagonal across the whole range of the target, with no systematic over- or under-estimation.

## Getting started

### Google Colab

Open the notebook in Colab, upload `Student_Performance.csv` to the session and run all cells.

### Locally

```bash
git clone https://github.com/<your-username>/student-performance-regression.git
cd student-performance-regression

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook student_performance_regression.ipynb
```

When running locally, skip the Google Drive mount line in the data loading cell.

## Authors

- Julia Sumiacher
- Nancy Lucía Cima
- Gonzalo Longo
