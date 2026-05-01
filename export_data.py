import os

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import torchmetrics
from model import MushroomClassifier
from torchmetrics.classification import BinaryAccuracy

DATA_PATH = "mushrooms.csv"
ORDINAL_COLUMNS = [
    "bruises",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "stalk-shape",
    "ring-number",
    "population",
]
ORDINAL_CATEGORIES = [
    ["f", "t"],
    ["a", "f"],
    ["c", "w"],
    ["n", "b"],
    ["t", "e"],
    ["n", "o", "t"],
    ["a", "c", "n", "s", "v", "y"],
]


def build_preprocessor(feature_columns):
    one_hot_columns = [column for column in feature_columns if column not in ORDINAL_COLUMNS]
    return ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COLUMNS,
            ),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), one_hot_columns),
        ]
    )


def get_preprocessor():
    if not os.path.exists(DATA_PATH):
        return None, None, None
    df = pd.read_csv(DATA_PATH)
    feature_columns = df.drop("class", axis=1).columns.tolist()
    preprocessor = build_preprocessor(feature_columns)
    preprocessor.fit(df[feature_columns])
    input_dim = preprocessor.transform(df[feature_columns].iloc[[0]]).shape[1]
    return preprocessor, feature_columns, input_dim



def prepare_data():
    df = pd.read_csv(DATA_PATH)

    y = df['class'].map({'e': 0, 'p': 1}).astype('float32')
    X = df.drop('class', axis=1)
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = build_preprocessor(feature_columns)

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32)

    return X_train, X_test, y_train, y_test

def train_and_save_model():
    X_train, X_test, y_train, y_test = prepare_data()
    model = MushroomClassifier(X_train.shape[1])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    accuracy_fn = BinaryAccuracy()
    epochs = 200
    for epoch in range(epochs):
        model.train()
        logits = model(X_train).squeeze()
        loss = loss_fn(logits, y_train)

        predictions = torch.round(torch.sigmoid(logits))
        acc = accuracy_fn(predictions, y_train.int()) * 100
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            test_logits = model(X_test).squeeze()
            test_predictions = torch.round(torch.sigmoid(test_logits))
            test_acc = accuracy_fn(test_predictions, y_test.int()) * 100

        if epoch % 10 == 0:
            print(
                f"Epoch: {epoch} | Loss: {loss:.4f} | Train Accuracy: {acc:.2f}% | Test Loss: {loss:.4f} | Test Accuracy: {test_acc:.2f}%"
            )
        
    print("Final Test Accuracy: {:.2f}%".format(test_acc))
    torch.save(model.state_dict(), 'mushroom_classifier.pth')
    return model, test_acc

def load_and_test_model():
    X_train, X_test, y_train, y_test = prepare_data()
    model = MushroomClassifier(X_test.shape[1])
    model.load_state_dict(torch.load('mushroom_classifier.pth'))
    model.eval()
    with torch.inference_mode():
        test_logits = model(X_test).squeeze()
        test_predictions = torch.round(torch.sigmoid(test_logits))
        accuracy_fn = BinaryAccuracy()
        test_acc = accuracy_fn(test_predictions, y_test.int()) * 100
    print("Final Test Accuracy: {:.2f}%".format(test_acc))
    sample_input = X_test[0].unsqueeze(0)
    with torch.inference_mode():
        sample_logit = model(sample_input).squeeze()
        sample_prediction = torch.round(torch.sigmoid(sample_logit))
    class_label = 'edible' if sample_prediction.item() == 0 else 'poisonous'
    print(f"Sample Input Prediction: {class_label} (Logit: {sample_logit.item():.4f})")
    
if __name__ == "__main__":
    model, test_acc = train_and_save_model()
    load_and_test_model()
    print(f"Model trained and saved with final test accuracy: {test_acc:.2f}%")

