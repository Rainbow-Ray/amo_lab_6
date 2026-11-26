import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
import joblib

def train():
    print("Загрузка датасета...")
    df = sns.load_dataset('titanic')

    features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'embarked']
    target = 'fare'

    df = df[features + [target]].copy()

    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna('S')

    df = pd.get_dummies(df, columns=['sex', 'embarked'], drop_first=True)

    # Разделяем на X и y
    X = df.drop(columns=[target])
    y = df[target]

    print("Обучение модели...")
    model = LinearRegression()
    model.fit(X, y)

    # Сохраняем модель И список колонок (чтобы API знал правильный порядок)
    model_data = {
        'model': model,
        'columns': X.columns.tolist()
    }
    joblib.dump(model_data, 'model.pkl')
    print("Модель успешно сохранена в model.pkl")

if __name__ == "__main__":
    train()