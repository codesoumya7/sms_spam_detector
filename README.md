# SMS Spam Detector

A machine learning project that classifies SMS messages as spam or not spam,
compares three models, and serves the best one in a Streamlit app.

## Problem
Spam and phishing messages are a real security problem. Because only about 13%
of messages are spam, accuracy alone is misleading, so I compare models using
precision, recall and F1 on the spam class.

## Dataset
UCI SMS Spam Collection (via Kaggle): 5,572 messages, 4,825 ham and 747 spam.
Download `spam.csv` from Kaggle and place it in the project folder.

## Approach
1. Load data with pandas, rename columns, map ham=0 and spam=1.
2. Lowercase text and remove punctuation.
3. Stratified 80/20 train/test split (random_state=42).
4. scikit-learn Pipelines: TF-IDF + (Naive Bayes | Logistic Regression | Linear SVM).
   Logistic Regression and SVM use class_weight="balanced".
5. Compare on the same 1,115-message test set (149 spam).
6. Inspect misclassified messages and top spam/ham words.
7. Save the chosen pipeline with joblib and serve it in Streamlit.

## Results (spam class, test set)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.9525 | 1.0000 | 0.6443 | 0.7837 |
| Logistic Regression | 0.9767 | 0.9073 | 0.9195 | 0.9133 |
| Linear SVM | 0.9857 | 0.9716 | 0.9195 | 0.9448 |

I chose **Linear SVM**: best F1, catching about 92% of spam with only 4 real
messages wrongly flagged (out of 966).

## Limitations
- Small test set (149 spam), so small differences are not strong evidence.
- Model was chosen using the test set; cross-validation would be more rigorous.
- The app's confidence is a sigmoid of the SVM score, not a calibrated probability.
- Cleaning removes punctuation without adding a space, which glues some words together.

## How to run
```
pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
