# Sprawozdanie nr 2
![PBS WTIiE logo CMYK poziom PL-01.png](https://pbs.edu.pl/upload/media/default/0001/01/b6cecfbda538ed95961609f41725eeecb1c0aaff.svg) <br>
**Nazwa ćwiczenia:** MLflow; Wersjonowanie modelu; Logowanie hiperparametrów i metryk; <br>
**Przedmiot:** Nowoczesne techniki przetwarzania danych [LAB]<br>
**Student grupa:** Szymon Piórkowski, gr. I <br>
**Data ćwiczeń:** 11.03.2026 r. <br>
**Data oddania sprawozdania:** 15.03.2026 r. <br>

## 1. Cel ćwiczenia
Celem ćwiczenia było praktyczne poznanie narzędzia MlFlow i jego podstawowych funkcji.

## 2. Przebieg ćwiczenia

### **Część właściwa zadania**

### Zadanie 1: Przygotowanie środowiska i instalacja MLflow
1. Stwórz nowe środowisko wirtualne w Pythonie (np. venv lub conda). Zainstaluj w tym  środowisku pakiet mlflow; 

Na początku przygotowano środowisko wirtualne w Pythonie za pomocą komendy:
```powershell
python3 -m venv venv
source venv/bin/activate
```
Zainstalowałem wymaganą bibliotekę mlflow, która służy do zarządzania eksperymentami uczenia maszynowego, zapisywania modeli oraz monitorowania wyników treningu:
```powershell
pip install mlflow
```
2. Uruchom lokalny serwer MLflow (komenda w konsoli – „mlflow ui” lub „python3 -m mlflow ui”). Sprawdź w przeglądarce (np. pod adresem http://127.0.0.1:5000) czy interfejs MLflow działa poprawnie; 


Uruchomiłem lokalny serwer MLflow za pomocą komendy:
```powershell
mlflow ui
```
Serwer ten udostępnia interfejs webowy, który pozwala przeglądać eksperymenty, analizować parametry modelu oraz porównywać wyniki różnych uruchomień modelu. Po uruchomieniu serwera sprawdzono jego poprawne działanie:

![Screenshot from 2026-03-12 21-49-22.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-12%2021-49-22.png)

### Zadanie 2: Stworzenie prostego eksperymentu MLflow z logowaniem hiperparametrów i metryk 
1. Wybierz prosty model (np. regresja liniowa, regresja logistyczna, klasyfikacja drzewem decyzyjnym) z użyciem scikit-learn lub innej biblioteki. 

Utworzono eksperyment uczenia maszynowego z wykorzystaniem zbioru danych Wine, które zawiera cechy chemiczne różnych próbek wina oraz odpowiadające im klasy. Do budowy modelu wykorzystano regresję logistyczną. Przed trenowaniem modelu zastosowano standaryzację. Po wytrenowaniu wykonano predykcję na zbiorze testowym, a następnie obliczono metrykę accuracy. 
```python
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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# parametry modelu
max_iter = 3000
solver = "lbfgs"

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

    print("Trening zakończony!")
    print(f"Accuracy: {acc:.4f}")
```

2. Uruchom model za pomocą komendy „python3 train.py”. Upewnij się, że serwer MLflow (mlflow ui) nadal jest uruchomiony w innym oknie terminala. Jeśli nie jest, uruchom go ponownie. Po wykonaniu skryptu przejdź w przeglądarce do interfejsu MLflow. Zobaczysz nowy eksperyment (zazwyczaj o nazwie Default), a w nim pojedynczy Run zawierający: Zalogowany parametr max_depth; Zalogowaną metrykę accuracy; Zapisany model (w zakładce Artifacts);

Wszystkie istotne informacje o eksperymencie zostały zapisane w MLflow w tym: użyty model, wykorzystany zbiór danych, hiperparametry modelu, metryka jakości, wytrenowany model zapisany jako artefakt: 
![Screenshot from 2026-03-12 21-58-13.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-12%2021-58-13.png)

### Zadanie 3: Porównanie eksperymentów poprzez zmianę hiperparametrów 
1. W pliku train.py dodaj pętlę (lub manualnie odpalaj skrypt kilka razy) z różnymi wartościami hiperparametrów (np. max_depth = 3, 5, 7 itp.); 

Zmodyfikowano skrypt treningowy w celu sprawdzenia wpływu hiperparametrów na działanie modelu. Skrypt został uruchomiony z różnymi wartościami max_iter.
```python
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
```

2. W interfejsie MLflow UI porównaj wyniki poszczególnych run’ów i sprawdź, która konfiguracja hiperparametrów daje najlepszy wynik wybranej metryki; 

Każdy z przedstawionych runów odpowiada innemu uruchomieniu modelu z różnymi wartościami hiperparametru. 

![Screenshot from 2026-03-12 22-24-53.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-12%2022-24-53.png)

Porównuje kilka runów. W analizowanych eksperymentach model osiągnął identyczną wartość accurancy niezależnie od max_iter.

![Screenshot from 2026-03-12 22-25-01.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-12%2022-25-01.png)

### Zadanie 4: Rejestrowanie i wersjonowanie modelu w MLflow

1. Po każdym run’ie (z poprzednich zadań) w MLflow UI w sekcji Artifacts zobaczysz plik model (to zapisany model). Rozwiń model i zauważ, że MLflow zapisuje m.in. plik MLmodel i conda.yaml(lub requirements.txt);

W sekcji Artifacts pojawił się zapisany model oraz pliki konfiguracyjne środowiska. 
![Screenshot from 2026-03-13 22-40-22.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-13%2022-40-22.png)

2. Jeśli chcesz skorzystać z wbudowanego Model Registry (czyli rejestru modeli), uruchom MLflow tak, aby był podłączony do bazy danych do przechowywania informacji o modelach (wymaga to dodatkowej konfiguracji). To jednak wykracza poza podstawowy zakres – na naszych laboratoriach wystarczy standardowy mlflow ui; 

W ćwiczeniu nie korzystałem z funkcji Model Registry, dlatego w szczegółach runu w sekcji Registered models widnieje wartość None. Oznacza to, że model jest zapisany jedynie jako artefakt w ramach danego eksperymentu.

3. Uruchamiając skrypt train.py wiele razy z różnymi parametrami, tworzysz de facto różne wersje w MLflow (choć wszystkie lądują w sekcji Artifacts w poszczególnych run’ach). Dzięki temu możesz się cofnąć do dowolnej wersji modelu i wczytać ją po ID run’u. Dodaj kilka zdjęć z różnych wersji modelu do sprawozdania; 

Uruchomiono kilka razy skrypt treningowy z różnymi parametrami, aby stworzyć różne wersje modelu. W MLflow każde uruchomienie zapisuje się jako osobny run. 
![Screenshot from 2026-03-13 22-38-43.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-13%2022-38-43.png)
![Screenshot from 2026-03-13 22-38-48.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-13%2022-38-48.png)
![Screenshot from 2026-03-13 22-38-53.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-13%2022-38-53.png)
![Screenshot from 2026-03-13 22-38-59.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-13%2022-38-59.png)


### Zadanie 5: Wykorzystanie modelu zarejestrowanego w MLflow 
1. Załóżmy, że chcesz wczytać model z jednego z poprzednich run’ów. Każdy run w MLflow ma swój unikatowy Run ID. W nowym skrypcie (np. predict.py) załaduj model; 

W nowym skrypcie wczytano wcześniej zapisany model z MLflow, korzystając z unikatowego identyfikatora Run ID. Do tego celu użyto funkcji mlflow.sklearn.load_model().

```python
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

```
2. Przetestuj poprawność działania modelu, używając przykładowych danych (np. pojedynczej próbki lub małego zbioru testowego). Dla przykładowej próbki z Iris może to być np. klasa 0; 

Model został wczytany i przetestowany na przykładowych danych wejściowych. Dane zawierają 13 cech wejściowych ze zbioru Wine.

| alcohol | malic_acid |ash| alcalinity_of_ash | magnesium | total_phenols | flavanoids | nonflavanoid_phenols | proanthocyanins | color_intensity |hue| od280/od315_of_diluted_wines | proline |
|---------|------------|---|-------------------|-----------|---------------|------------|----------------------|-----------------|-----------------|---|------------------------------|---------|
| 13.2    | 2.7        |2.5| 18.5              | 100       | 2.5           | 2.9        | 0.3                  | 1.8             | 5.5             |1.0| 3.2                          | 1050    |

```python
sample = pd.DataFrame([[13.2, 2.7, 2.5, 18.5, 100, 2.5, 2.9, 0.3, 1.8, 5.5, 1.0, 3.2, 1050]])
```

3. Wyświetl przewidywane wartości lub prawdopodobieństwa klas, aby upewnić się, że model działa zgodnie z oczekiwaniami. 

Wyświetlono przewidywaną klasę oraz prawdopodobieństwa klas do poszczególnych klas. Wynik wskazał, że model zakwalifikował badaną próbkę do klasy 0.

![Screenshot from 2026-03-15 17-22-32.png](LAB2_zrzuty_ekranu/Screenshot%20from%202026-03-15%2017-22-32.png)

Na podstawie wyników można stwierdzić, że model działa poprawnie, ponieważ przewidywana klasa jest zgodna z oczekiwaniami (klasa 0).

## 3. Wnioski

* Narzędzie MLflow umożliwia wygodne śledzenie eksperymentów uczenia maszynowego w tym zapisywanie parametrów modeli, metryk jakości oraz wytrenowanych modeli. 
* Dzięki logowaniu hiperparametrów i metryk możliwe jest łatwe porównywanie różnych konfiguracji modelu.
* Każde uruchomienie modelu jest zapisywane jako osobny run, co pozwala przechowywać różne wersje modelu.
* Wczytywanie modelu na podstawie Run ID pozwala łatwo ponownie użyć wcześniej wytrenowanego modelu i wykonać predykcje na nowych danych. 