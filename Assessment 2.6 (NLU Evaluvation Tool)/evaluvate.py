# ==========================================
# Generalised NLU Evaluation Script
# ==========================================
# Requirements:
# pip install scikit-learn seqeval
# ==========================================

from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from seqeval.metrics import classification_report as seqeval_classification_report
from seqeval.scheme import IOB2


# =======================
# 1. Intent Evaluation
# =======================
def evaluate_intents(y_true, y_pred):
    print("\n==== Intent Classification Evaluation ====")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


# =======================
# 2. Entity Evaluation
# =======================
def evaluate_entities(y_true, y_pred):
    print("\n==== Entity Recognition Evaluation ====")
    print(seqeval_classification_report(y_true, y_pred, scheme=IOB2))


# =======================
# Example Usage
# =======================
if __name__ == "__main__":

    # Example intents
    true_intents = [
        "prepareBeverage",
        "prepareBeverage",
        "prepareBeverage",
        "prepareBeverage",
    ]
    pred_intents = [
        "prepareBeverage",
        "None",  # wrong prediction
        "prepareBeverage",
        "prepareBeverage",
    ]

    evaluate_intents(true_intents, pred_intents)

    # Example entities (IOB format)
    # Sentence: "Make me two cups of espresso"
    true_entities = [
        ["O", "O", "B-number_of_cups", "O", "O", "B-beverage_type"]
    ]
    pred_entities = [
        ["O", "O", "B-number_of_cups", "O", "O", "O"]  # missed espresso
    ]

    evaluate_entities(true_entities, pred_entities)
