# Medical Abstract Classifier

Classifies medical abstracts into 5 categories using NLTK, TF-IDF and Logistic Regression, with a Streamlit web app. Test accuracy is about 80%.

## Files
- `app.py`: Streamlit app
- `NLP_Lab_Final.ipynb`: NLP pipeline, training and evaluation
- `model.pkl`, `vectorizer.pkl`: trained model and TF-IDF vectorizer
- `requirements.txt`: libraries

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Dataset
[Medical Abstracts Text Classification Corpus](https://github.com/sebischair/Medical-Abstracts-TC-Corpus) by Schopf, Braun and Matthes (CC BY-SA 3.0). Duplicate and conflicting records were removed.
