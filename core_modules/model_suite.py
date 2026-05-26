from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

class DiagnosticEnsembleSuite:
    def __init__(self):
        """Initializes the clinical classification models."""
        self.models = {
            "Logistic Regression": LogisticRegression(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2),
            "Support Vector Machine": SVC(kernel='rbf', random_state=42),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(criterion='entropy', random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=42),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        }

    def train_all(self, X_train, y_train):
        """Iterates through and trains all diagnostic models."""
        for name, model in self.models.items():
            model.fit(X_train, y_train)

    def predict_all(self, X_test):
        """Generates predictions across the entire suite."""
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X_test)
        return predictions