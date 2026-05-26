from core_modules.data_processor import ClinicalDataProcessor
from core_modules.model_suite import DiagnosticEnsembleSuite
from core_modules.performance_evaluator import DiagnosticEvaluator

def main():
    print("==================================================")
    print(" CLINICAL DIAGNOSTIC INTELLIGENCE SUITE INITIATED ")
    print("==================================================\n")

    # 1. Configuration 
    # Let's target the Breast Cancer dataset first
    DATASET_PATH = "datasets/BreastCancer_data.csv"
    
    # NOTE: You will need to change 'diagnosis' to the exact target column 
    # name used in your specific CSV (e.g., 'Class', 'Outcome', or 'diagnosis')
    TARGET_COLUMN = "diagnosis"  

    print(f"[*] Ingesting patient telemetry from: {DATASET_PATH}")
    
    # 2. Process and Scale Data
    processor = ClinicalDataProcessor(filepath=DATASET_PATH, target_column=TARGET_COLUMN)
    X_train, X_test, y_train, y_test = processor.load_and_scale(test_size=0.25)
    print(f"[*] Data securely scaled and split. Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # 3. Initialize and Train the Suite
    print("\n[*] Spinning up Diagnostic Algorithms (SVM, XGBoost, Random Forest, etc.)...")
    engine = DiagnosticEnsembleSuite()
    engine.train_all(X_train, y_train)
    print("[*] All models trained successfully.")

    # 4. Generate Predictions
    print("[*] Running patient test data through the ensemble...")
    predictions = engine.predict_all(X_test)

    # 5. Evaluate Clinical Performance
    print("\n[*] Evaluating Clinical Metrics...")
    report, best_model = DiagnosticEvaluator.generate_clinical_report(y_test, predictions)

    # Output the Enterprise Report
    print("\n================= DIAGNOSTIC REPORT ==================")
    for model, metrics in report.items():
        print(f"{model}:")
        print(f"   -> Accuracy:    {metrics['Accuracy']:.4f}")
        if isinstance(metrics['Sensitivity'], float):
             print(f"   -> Sensitivity: {metrics['Sensitivity']:.4f} (True Positive Rate)")
        print("")
    
    print("==================================================")
    print(f" RECOMMENDED DEPLOYMENT ALGORITHM: {best_model.upper()}")
    print("==================================================\n")

if __name__ == "__main__":
    main()