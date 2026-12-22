import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
df=pd.read_csv(r"C:\Users\Pujitha\OneDrive\Documents\MyML\Classification_Project\data\spam.csv",encoding="latin-1")

'''
print(df.head())
print(df.tail())
df.info()
print(df.shape)
print(df.columns)
print(df.describe())

print(df.isnull().sum())
print(df.duplicated().sum())
'''
#DATA INSPECTION AND CLEANING
# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Remove duplicate records
df = df.drop_duplicates()

# Reset index
df.reset_index(drop=True, inplace=True)
'''
print(df.head())
print(df.shape)
print(df.duplicated().sum())
print(df.isnull().sum())


#EXPLORATORY DATA ANALYSIS

# counting spam and non spam messages
print(df["label"].value_counts())
#VISUALIZATION
#spam vs non-spam
count=df["label"].value_counts()
plt.bar(count.index,count.values)
plt.xlabel("Spam Category")
plt.ylabel("Number of messages")
plt.title("Spam vs Non-spam")
plt.show()

#length finding 
df["message_length"]=df["message"].apply(len)
print(df.groupby('label')['message_length'].describe())
#visualisation
sns.boxplot(data=df, x='label', y='message_length')
plt.title("Message Length: Ham vs Spam")
plt.xlabel("Message Type")
plt.ylabel("Number of Characters")
plt.show()

#Spam words finding and removing stopwords from them
nltk.download('stopwords')
stop_words=set(stopwords.words('english'))
spam_messages=df[df["label"]=='spam']['message']
spam_words="".join(spam_messages).lower().split()
filtered_spam_words=[word for word in spam_words if word not in stop_words]
word_counts=Counter(filtered_spam_words)
print(word_counts.most_common(20))

#Ham(Non-spam) words and removing stopwords from them
ham_messages = df[df['label'] == 'ham']['message']
ham_words = " ".join(ham_messages).lower().split()
filtered_ham_words = [
    word for word in ham_words
    if word not in stop_words
]
ham_word_counts = Counter(filtered_ham_words)
print(ham_word_counts.most_common(20))

#Visualization of top 10 most frequent words in spam messages
spam_top10 = word_counts.most_common(10)
words = [item[0] for item in spam_top10]
frequencies = [item[1] for item in spam_top10]
plt.figure(figsize=(10, 5))
plt.bar(words, frequencies)
plt.title("Top 10 Most Frequent Words in Spam Messages")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.show()

#Visualization of top 10 most frequent words in ham messages
ham_top10 = ham_word_counts.most_common(10)
words = [item[0] for item in ham_top10]
frequencies = [item[1] for item in ham_top10]
plt.figure(figsize=(10, 5))
plt.bar(words, frequencies)
plt.title("Top 10 Most Frequent Words in Ham Messages")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.show()
'''
X=df['message']
y=df['label']
y=y.map({'ham':0,'spam':1})

tfidf=TfidfVectorizer(
    lowercase=True,
    stop_words='english',
    max_features=5000
)
X_tfidf=tfidf.fit_transform(X)

print(X.shape)
print(X_tfidf.shape)
print(tfidf.get_feature_names_out()[:20])
print(X_tfidf.toarray()[:2])

X_train,X_test,y_train,y_test=train_test_split(
    X_tfidf,y,test_size=0.2,random_state=42,stratify=y
)

print(X_train.shape)
print(X_test.shape)

'''
#Multinomial naive bayers
from sklearn.naive_bayes import MultinomialNB
model=MultinomialNB()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("Actual labels:", y_test[:10].values)
print("Predicted labels:", y_pred[:10])

#Evaluation
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1-score:",f1_score(y_test,y_pred))
print("Confusion Matrix")
cm=confusion_matrix(y_test,y_pred)
print(cm)
print("Classification Report")
print(classification_report(y_test,y_pred))

#Visualization of confusion matrix
sns.heatmap(cm,annot=True,fmt='d',cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("confusion Matrix")
plt.show()
'''

#Performing model training using differnet algorithms
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)

models={
    "MultinnomialNB":MultinomialNB(),
    "RandomForestClassifier":RandomForestClassifier(n_estimators=100, random_state=42),
    "LogisticRegression":LogisticRegression(max_iter=1000),
    "LinearSVC":LinearSVC()
}

results=[]
for name,model in models.items():
    model.fit(X_train,y_train)
    predictions=model.predict(X_test)

    accuracy=accuracy_score(y_test,predictions)
    precision=precision_score(y_test,predictions)
    recall=recall_score(y_test,predictions)
    f1=f1_score(y_test,predictions)

    results.append({
        "Model name":name,
        "Accuracy":accuracy,
        "Precision":precision,
        "Recall":recall,
        "F1-score":f1
    })

results_df=pd.DataFrame(results)
print(results_df)

#Linear svc performedbest because it has high capability for working on high dimensional data
#Best algorithm-LinearSVC 
#HyperParameterTuning
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
X = df['message']
y = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        max_features=5000
    )),
    ('classifier', LinearSVC(max_iter=10000))
])
param_grid = {
    'classifier__C': [0.01, 0.1, 1, 10, 100]
}
cv=StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
grid_search=GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print("Best CV F1 Score:", grid_search.best_score_)
best_model = grid_search.best_estimator_

y_pred_tuned = best_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_tuned))
print("Precision:", precision_score(y_test, y_pred_tuned))
print("Recall:", recall_score(y_test, y_pred_tuned))
print("F1 Score:", f1_score(y_test, y_pred_tuned))

cm = confusion_matrix(y_test, y_pred_tuned)
print(cm)


#MODEL SAVING .pkl extension
import joblib
joblib.dump(best_model, "Classification_Project/models/scamshield_model.pkl")