from sklearn.metrics import accuracy_score, confusion_matrix

class DiagnosticEvaluator:
    @staticmethod
    def generate_clinical_report(y_test, predictions):
        """Evaluates models based on Accuracy and Medical Sensitivity."""
        report = {}
        best_model = None
        best_score = 0.0

        for model_name, y_pred in predictions.items():
            acc = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            
            # Extract clinical metrics for binary classification
            try:
                tn, fp, fn, tp = cm.ravel()
                # Sensitivity measures the proportion of actual positives correctly identified
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0 
            except ValueError:
                sensitivity = "N/A" # Fallback if dataset is not strictly binary

            report[model_name] = {
                "Accuracy": acc,
                "Sensitivity": sensitivity,
                "Confusion_Matrix": cm
            }
            
            # We select the best model based on overall accuracy for this general engine
            if acc > best_score:
                best_score = acc
                best_model = model_name

        return report, best_model