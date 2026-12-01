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
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score

df = prepare_data()
x = df["clean"]
y = df["sentiment"]
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.25,random_state=42,stratify=y)
model = make_pipeline(TfidfVectorizer(),LogisticRegression(max_iter=1000))
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions( y_test, y_pred, labels=["Negative", "Netural", "Positive"], cmap="Blues")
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


x = df["clean"]
y = df["category_1"]
x_train, x_test, y_train, y_test = train_test_split( x, y, test_size=0.25, random_state=42, stratify=y)
knn_model = make_pipeline( TfidfVectorizer(), KNeighborsClassifier( n_neighbors=3, metric="cosine", algorithm="brute"))
knn_model.fit(x_train, y_train)
y_pred = knn_model.predict(x_test)
print("\nKNN - Category Classification")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report( y_test, y_pred, zero_division=0))

knn_models = {
    "TF-IDF + Cosine": make_pipeline(
        TfidfVectorizer(),
        KNeighborsClassifier(
            n_neighbors=3,
            metric="cosine",
            algorithm="brute"
        )
    ),
    "Binary + Cosine": make_pipeline(CountVectorizer(binary=True), KNeighborsClassifier(n_neighbors=3, metric="cosine", algorithm= "brute"))
}

for name, clf in knn_models.items():
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("Macro F1:", f1_score(y_test, pred, average="macro"))