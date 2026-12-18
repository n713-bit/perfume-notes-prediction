Perfume Notes Prediction
A Streamlit and machine-learning application that predicts likely Top Notes, Heart Notes, and Base Notes from perfume characteristics.
Project files
app.py — Streamlit application and machine-learning workflow.
perfumes_cleaned.csv — cleaned perfume dataset used by the application.
requirements.txt — Python dependencies.
README.md — project documentation.
Features
Predicts the three perfume note groups.
Uses TF-IDF to convert descriptive characteristics into numerical features.
Uses One-vs-Rest Logistic Regression for multi-label classification.
Shows dataset statistics and common fragrance notes.
Includes holdout evaluation with Micro-F1, precision, and recall.
Run locally
Install Python 3.10 or newer.
Open a terminal in this project folder.
Install dependencies:
pip install -r requirements.txt
Start the application:
streamlit run app.py
Deploy with Streamlit Community Cloud
Upload all four project files to the same GitHub repository.
In Streamlit Community Cloud, create or open the app.
Set the main file path to app.py.
Deploy the app. Streamlit installs packages from requirements.txt.
Dataset format
The CSV must contain these columns:
house
concentration
family
secondary_family
character
seasons
times_of_day
top_notes
heart_notes
base_notes
Note lists are separated by semicolons.
Important note about model results
The model scores are estimates based on a holdout split. They can vary with the dataset and label distribution. Predictions are not guaranteed to match a perfume's official formula.
