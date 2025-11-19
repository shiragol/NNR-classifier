import time
import json
import pandas as pd
from pandas import DataFrame
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from typing import List


def load_file(file_path: str):
    # Load a CSV file and handle errors
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
    except pd.errors.EmptyDataError:
        print(f"Error: File {file_path} is empty.")
    except pd.errors.ParserError:
        print(f"Error: File {file_path} could not be parsed.")
    except Exception as e:
        print(f"Unexpected error loading file {file_path}: {e}")
    return None


def data_init(train_data, valid_data, df_test):
    # Split data into features and labels
    y_train = train_data["class"]
    y_valid = valid_data["class"]
    x_train = train_data.drop(columns=["class"])
    x_valid = valid_data.drop(columns=["class"])

    # Scale the feature data
    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
    x_valid_scaled = pd.DataFrame(scaler.fit_transform(x_valid), columns=x_valid.columns)
    x_test_scaled = pd.DataFrame(scaler.fit_transform(df_test), columns=df_test.columns)

    return x_train_scaled, x_valid_scaled, x_test_scaled, y_train, y_valid


def get_radius_range(train_valid_distances):
    # Generate range of radius values to test
    min_rad = np.min(train_valid_distances)
    mean_rad = np.mean(train_valid_distances)
    steps = 30
    return np.linspace(min_rad, mean_rad, steps)


def get_optimal_radius(y_train, y_valid, train_valid_distances):
    # Find the best radius by evaluating accuracy
    best_radius = 0
    best_accuracy = 0
    radius_range = get_radius_range(train_valid_distances)

    for radius in radius_range:
        predictions = predict_using_nnr(y_train, radius, train_valid_distances)
        accuracy = accuracy_score(y_valid, predictions)

        # Update best radius and accuracy if improved
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_radius = radius

    return best_radius


def predict_using_nnr(y_train, radius, distances):
    # Predict labels using radius-based nearest neighbors
    predictions = list()

    for distance in distances:
        # Get indices of neighbors within the radius
        neighbors = np.where(distance <= radius)[0]

        if len(neighbors) > 0:
            neighbors_labels = y_train.iloc[neighbors]
            unique_labels, counts = np.unique(neighbors_labels, return_counts=True)
            predictions.append(unique_labels[np.argmax(counts)])
        else:
            # Use the closest neighbor as fallback
            predictions.append(y_train.iloc[np.argmin(distance)])

    return predictions


def classify_with_NNR(data_trn: str, data_vld: str, df_tst: DataFrame) -> List:
    # Classify test data using nearest neighbors with radius
    print(f'starting classification with {data_trn}, {data_vld}, predicting on {len(df_tst)} instances')

    # Load and preprocess data
    train_data = load_file(data_trn)
    valid_data = load_file(data_vld)

    if train_data is None or valid_data is None:
        print("Error: Unable to load training or validation data.")
        return []

    x_train_scaled, x_valid_scaled, x_test_scaled, y_train, y_valid = data_init(train_data, valid_data, df_tst)

    # Compute pairwise distances
    train_valid_distances = cdist(x_valid_scaled, x_train_scaled, metric='euclidean')
    train_test_distances = cdist(x_test_scaled, x_train_scaled, metric='euclidean')

    # Find optimal radius and make predictions
    best_radius = get_optimal_radius(y_train, y_valid, train_valid_distances)
    predictions = predict_using_nnr(y_train, best_radius, train_test_distances)

    return predictions



# todo: fill in your student ids
students = {'id1': '319089223'}

if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    df = pd.read_csv(config['data_file_test'])
    predicted = classify_with_NNR(config['data_file_train'],
                                  config['data_file_validation'],
                                  df.drop(['class'], axis=1))

    labels = df['class'].values
    if not predicted:  # empty prediction, should not happen in your implementation
        predicted = list(range(len(labels)))

    assert(len(labels) == len(predicted))  # make sure you predict label for all test instances
    print(f'test set classification accuracy: {accuracy_score(labels, predicted)}')

    print(f'total time: {round(time.time()-start, 0)} sec')
