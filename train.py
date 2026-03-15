import mlflow
import mlflow.sklearn

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ustawienie miejsca zapisu
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# ustawienie nazwy eksperymentu
mlflow.set_experiment("LAB2")

# wczytanie zbioru danych
wine = load_wine()
X = wine.data
y = wine.target
# podział danych na zbiór treningowy i testowy (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
solver = "lbfgs"
# różne konfiguracje hiperparametrów modelu
max_iters = [200, 500, 1000, 3000]

best_acc = 0
best_max_iter= None

for max_iter in max_iters:
    # pipeline: skalowanie + model
    model = Pipeline([
        ("scaler", StandardScaler()),  # standaryzacja cech
        ("classifier", LogisticRegression(
            max_iter=max_iter,
            solver=solver,
            random_state=42
        ))  # model
    ])

    # rozpoczęcie treningu w MLflow
    with mlflow.start_run():

        # trening
        model.fit(X_train, y_train)

        # predykcja
        y_pred = model.predict(X_test)

        # obliczenie accuracy
        acc = accuracy_score(y_test, y_pred)

        # zapis parametrów
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("dataset", "Wine")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("solver", solver)

        # zapis metryki
        mlflow.log_metric("accuracy", acc)

        # zapis modelu jako artefaktu
        mlflow.sklearn.log_model(model, name="model")

        print(f"Run zakonczony dla max_iter={max_iter}, solver={solver} z accuracy={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_max_iter = max_iter

print(f"Najlepszy wynik: {best_acc:.4f} dla konfiguracji: {best_max_iter}")