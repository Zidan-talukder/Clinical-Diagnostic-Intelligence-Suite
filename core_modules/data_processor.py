import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class ClinicalDataProcessor:
    def __init__(self, filepath, target_column):
        """Initializes the processor and loads the medical dataset."""
        self.filepath = filepath
        self.target_column = target_column
        self.scaler = StandardScaler()

    def load_and_scale(self, test_size=0.25, random_state=42):
        """Loads data, splits it, and applies feature scaling universally."""
        dataset = pd.read_csv(self.filepath)
        
        # Isolate features (X) and diagnosis target (y)
        X = dataset.drop(columns=[self.target_column]).values
        y = dataset[self.target_column].values

        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Apply Feature Scaling (Crucial for KNN, SVM, and Logistic Regression)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test