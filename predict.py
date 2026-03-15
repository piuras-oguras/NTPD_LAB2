import mlflow.sklearn
import pandas as pd

# ustawienie miejsca zapisu
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# wczytywanie modelu z MLflow
loaded_model = mlflow.sklearn.load_model('runs:/e0d3e1bc220a426e8e9ef0098079d3cf/model')

print("Model wczytany")

# przykładowa próbka z datasetu Wine
sample = pd.DataFrame([[13.2, 2.7, 2.5, 18.5, 100, 2.5, 2.9, 0.3, 1.8, 5.5, 1.0, 3.2, 1050]])
prediction = loaded_model.predict(sample) # predykcja
probabilities = loaded_model.predict_proba(sample) # prawdopodobieństwo klas

print(f"Przewidywana klasa: {prediction[0]}") # wynik powinien być 0
print(f"Prawdopodobieństwo klas: {probabilities}")