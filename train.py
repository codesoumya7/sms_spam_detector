from sklearn.pipeline import Pipeline
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the CSV. This file is not UTF-8, so we tell pandas it is latin-1.
df = pd.read_csv("spam.csv", encoding="latin-1")

# 2. Keep only the two columns we need: v1 (ham/spam) and v2 (message text).
df = df[["v1", "v2"]]

# 3. Give the columns clearer names.
df = df.rename(columns={"v1": "label", "v2": "text"})

# 4. Turn the words into numbers: ham -> 0, spam -> 1.
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# 5. Look at what we have.
print(df.shape)                 # (number of rows, number of columns)
print(df.head())                # first 5 rows
print(df["label"].isna().sum()) # how many labels failed to convert (should be 0)

# 6. How many ham (0) and spam (1) messages do we have?
print(df["label"].value_counts())

# 7. The same thing as percentages.
print(df["label"].value_counts(normalize=True) * 100)

# 8. Make a cleaned copy of the text (we keep the original column too).
#    First: lowercase, so "FREE" and "free" count as the same word.
df["clean_text"] = df["text"].str.lower()

#    Second: remove punctuation. [^\w\s] means "anything that is NOT
#    a letter/digit/underscore and NOT whitespace", and we replace it with nothing.
df["clean_text"] = df["clean_text"].str.replace(r"[^\w\s]", "", regex=True)

# 9. Compare before and after for a few spam messages.
print(df[df["label"] == 1][["text", "clean_text"]].head(3).to_string())

# 10. X = the input (message text), y = the answer we want to predict (0/1).
X = df["clean_text"]
y = df["label"]

# 11. Split: 80% to learn from (train), 20% kept hidden for testing (test).
#     stratify=y keeps the spam percentage the same in both parts.
#     random_state=42 makes the split identical every time we run.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 12. Check the sizes and that the spam share is the same in both parts.
print(len(X_train), len(X_test))
print(y_train.value_counts(normalize=True) * 100)
print(y_test.value_counts(normalize=True) * 100)

# 13. A Pipeline chains steps: text -> TF-IDF numbers -> classifier.
nb_model = Pipeline([
    ("tfidf", TfidfVectorizer()),   # step 1: turn text into numbers
    ("clf", MultinomialNB()),       # step 2: Naive Bayes classifier
])

# 14. Train on the training data only.
nb_model.fit(X_train, y_train)

# 15. Predict on the test data (messages the model has never seen).
y_pred = nb_model.predict(X_test)

# 16. Scores for the spam class (label 1).
print("Naive Bayes")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1       :", f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# 13. Three Pipelines, stored in a dictionary: name -> model.
#     Every model gets the same TF-IDF step, so the comparison is fair.
models = {
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", MultinomialNB()),
    ]),
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]),
    "Linear SVM": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LinearSVC(class_weight="balanced")),
    ]),
}

# 14. Train each model, test it, and store its scores.
results = []
for name, model in models.items():
    model.fit(X_train, y_train)          # learn from training data only
    y_pred = model.predict(X_test)       # predict on the unseen test data

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
    })

    print(name)
    print(confusion_matrix(y_test, y_pred))   # [[TN, FP], [FN, TP]]
    print()

# 15. Turn the list of results into a table and print it.
results_df = pd.DataFrame(results).round(4)
print(results_df.to_string(index=False))

# 16. The model we chose (already trained in the loop above).
best_model = models["Linear SVM"]

# 17. Predictions from our chosen model on the test set.
best_pred = best_model.predict(X_test)

# 18. Build a small table: original text, true label, predicted label.
#     X_test.index holds the original row numbers, so we can fetch the
#     un-cleaned text from df (easier to read than clean_text).
test_df = pd.DataFrame({
    "text": df.loc[X_test.index, "text"],
    "actual": y_test,
    "predicted": best_pred,
})

# 19. False positives: really ham (0), but predicted spam (1).
false_pos = test_df[(test_df["actual"] == 0) & (test_df["predicted"] == 1)]

# 20. False negatives: really spam (1), but predicted ham (0).
false_neg = test_df[(test_df["actual"] == 1) & (test_df["predicted"] == 0)]

print("FALSE POSITIVES (ham flagged as spam):", len(false_pos))
for msg in false_pos["text"]:
    print("-", msg)

print()
print("FALSE NEGATIVES (spam we missed):", len(false_neg))
for msg in false_neg["text"]:
    print("-", msg)

# 21. Pull the two steps back out of the trained pipeline.
tfidf = best_model.named_steps["tfidf"]
clf = best_model.named_steps["clf"]

words = tfidf.get_feature_names_out()   # every word the model knows
weights = clf.coef_[0]                  # one weight per word, same order

# 22. argsort gives the positions of the weights from lowest to highest.
order = weights.argsort()

print("TOP 15 words pushing toward HAM (not spam):")
for i in order[:15]:
    print(words[i], round(weights[i], 3))

print()
print("TOP 15 words pushing toward SPAM:")
for i in order[-15:][::-1]:             # last 15, reversed so biggest is first
    print(words[i], round(weights[i], 3))

# 23. Save the trained pipeline (TF-IDF + SVM together) to one file.
joblib.dump(best_model, "spam_model.joblib")

# 24. Save the comparison table too, so the Streamlit app can show it.
results_df.to_csv("results.csv", index=False)

# 25. Quick test: load the model back and try it on a new message.
loaded = joblib.load("spam_model.joblib")
print(loaded.predict(["free entry! txt WIN to 80082 to claim your prize"]))
print(loaded.predict(["ok i will call you later"]))