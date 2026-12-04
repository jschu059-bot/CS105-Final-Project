from phase_2 import prepare_data
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn import svm, datasets
from sklearn.svm import SVC
from sklearn.feature_extraction.text import CountVectorizer

#1
df = prepare_data()
x = df["clean"]
y = df["sentiment"]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.25,random_state=42,stratify=y)
model = make_pipeline(TfidfVectorizer(),LogisticRegression(max_iter=1000))
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions( y_test, y_pred, labels=["Negative", "Neutral", "Positive"], cmap="Blues")
plt.title("Logistic Regression - Sentiment Classification")
plt.show()

vectorizers = { "BoW": CountVectorizer(), "TF-IDF": TfidfVectorizer()}

for name, vectorizer in vectorizers.items():
    clf = make_pipeline( vectorizer, LogisticRegression(max_iter=1000))
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)

    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Macro F1:", f1_score(y_test, pred, average="macro"))

print("Result Analysis:\n")
print("Logistic Regression achieved 60% accuracy using TF-IDFand 65% accuracy using Bag-of-Words.")
print("BoW performed slightly better than TF-IDF on this dataset. This may be because our corpus is relatively small.")
print("Sentiment classification is challenging because documents with different sentiments may contain similar words.")

#2
x = df["clean"]
y = df["category_1"]
x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.25, random_state=42, stratify=y)
knn_model = make_pipeline( TfidfVectorizer(), KNeighborsClassifier( n_neighbors=3, metric="cosine", algorithm="brute"))
knn_model.fit(x_train, y_train)
y_pred = knn_model.predict(x_test)
print("\nKNN - Category Classification")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report( y_test, y_pred, zero_division=0))

knn_models = {"TF-IDF + Cosine": make_pipeline( TfidfVectorizer(),KNeighborsClassifier(n_neighbors=3, metric="cosine", algorithm="brute")),
    "Binary + Cosine": make_pipeline(CountVectorizer(binary=True), KNeighborsClassifier(n_neighbors=3, metric="cosine", algorithm= "brute"))
}

for name, clf in knn_models.items():
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Macro F1:", f1_score(y_test, pred, average="macro"))

print("Result Analysis:\n")
print("KNN achieved 85% accuracy using TF-IDF and cosine similarity.")
print("Cosine similarity helps measure similarity between documents.")
print("The imbalanced category distribution may affect minority category predictions.")
    
#3
x = df["clean"]
y = df["type"]
x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.25, random_state=42,stratify=y)
nb_model = make_pipeline( CountVectorizer(), MultinomialNB())
nb_model.fit(x_train, y_train)
y_pred = nb_model.predict(x_test)
print("\nNaive Bayes - Single vs Mixed Classification")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

print("Result Analysis:\n")
print("Naive Bayes achieved 65% accuracy.")
print("Single and mixed documents may contain overlapping vocabulary.")
print("Word frequency alone may not be sufficient to distinguish them.")


nb_models = {
    "BoW": make_pipeline( CountVectorizer(), MultinomialNB()),
    "TF-IDF": make_pipeline( TfidfVectorizer(), MultinomialNB()),
    "Binary": make_pipeline( CountVectorizer(binary=True), MultinomialNB())
}

for name, clf in nb_models.items():
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    print({name})
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Macro F1:", f1_score( y_test, pred, average="macro", zero_division=0))

#4
df["has_category_2"] = ((df["category_1"].astype(str) == "2") | (df["category_2"].astype(str) == "2")).astype(int)
x = df["clean"]
y = df["has_category_2"]
print("\nCategory 2 Detection Distribution:")
print(y.value_counts())
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
svm_model = make_pipeline( TfidfVectorizer(norm="l2"), SVC(kernel="linear", C=1.0))
svm_model.fit(x_train, y_train)
y_pred = svm_model.predict(x_test)
print("\nSVM - Category 2 Detection")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report( y_test, y_pred, zero_division=0))

svm_models = {
    "TF-IDF + Linear SVM": make_pipeline( TfidfVectorizer(norm="l2"), SVC(kernel="linear", C=1.0)),
    "Binary + Linear SVM": make_pipeline(CountVectorizer(binary=True), SVC(kernel="linear", C=1.0))
}

for name, clf in svm_models.items():
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)

    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Macro F1:", f1_score(
        y_test, pred, average="macro", zero_division=0
    ))

print("\nResult Analysis:\n")
print("Linear SVM achieved 90% accuracy in detecting CS-related documents.")
print("Technical vocabulary may make CS documents easier to identify.")
print("TF-IDF and binary representations were compared to evaluate feature effectiveness.")