import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

fake=pd.read_csv("fake.csv")
real=pd.read_csv("true.csv")
fake['label']=0
real['label']=1

df=pd.concat([fake,real],axis=0)
df=df.sample(frac=1).reset_index(drop=True)


from nltk.corpus import stopwords
nltk.download('stopwords')

stop_words=set(stopwords.words('english'))

def clean_text(text):
    text=str(text).lower()
    text=re.sub(r'[^a-zA-Z]',' ',text)
    words=text.split()
    words=[w for w in words if w not in stop_words]
    return " ".join(words)
df['text']=df['text'].apply(clean_text)

x=df['text']
y=df['label']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

vectorizer=TfidfVectorizer(max_features=5000)
x_train_vec=vectorizer.fit_transform(x_train)
x_test_vec=vectorizer.transform(x_test)

model=LinearSVC()
model.fit(x_train_vec,y_train)
y_pred=model.predict(x_test_vec)
print("Accuracy:",accuracy_score(y_test,y_pred))


def predict_news(news):
    cleaned=clean_text(news)
    vec=vectorizer.transform([cleaned])
    result=model.predict(vec)[0]
    return "fake News" if result==1 else "Real news"
print(predict_news("govt launches new helathcare schema"))