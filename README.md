# 🛡️ ScamShield – SMS Spam Detection System

An end-to-end Machine Learning application that classifies SMS messages as **Spam** or **Ham (Genuine)** using Natural Language Processing and Linear Support Vector Classification.

##  Live Demo

**Try ScamShield here:**

https://scamshield-spam-detector.streamlit.app/

##  Project Overview

ScamShield helps identify potentially unwanted or suspicious SMS messages.

Users can enter an SMS message, and the trained Machine Learning model predicts whether it is Spam or Ham.

###  Features

- SMS spam and ham classification.
- TF-IDF text feature extraction.
- Machine Learning prediction using LinearSVC.
- Interactive Streamlit web application.
- Dark and Light themes.
- Detection history.
- Clear message and history options.

##  Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF
- LinearSVC
- Streamlit
- Joblib

##  Machine Learning Approach

1. Dataset collection – SMS Spam Collection dataset.
2. Data cleaning – Removed duplicate records and selected required columns.
3. Text preprocessing – Converted text into numerical features using TF-IDF.
4. Model training – Compared multiple classification algorithms.
5. Hyperparameter tuning – Used GridSearchCV to optimize LinearSVC.
6. Evaluation – Evaluated the model using classification metrics.
7. Deployment – Deployed the application using Streamlit Community Cloud.

##  Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 98.07% |
| Precision | 97.44% |
| Recall | 87.02% |
| F1-Score | 91.94% |

**Best Model:** LinearSVC

##  Project Structure

```text
ScamShield/
│
├── data/
│   └── spam.csv
│
├── models/
│   └── scamshield_model.pkl
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

##  Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/N230169/ScamShield/
```

**2. Navigate to the project folder**

```bash
cd ScamShield
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python -m streamlit run app.py
```

##  Disclaimer

A Ham prediction does not guarantee that a message is safe. ScamShield is a machine learning classification tool and may occasionally produce incorrect predictions.

##  Developed By

**Pujitha Bollam**

Machine Learning Project – ScamShield
