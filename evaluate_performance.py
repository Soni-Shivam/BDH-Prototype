import pandas as pd
from main_pipeline import get_book_state, evaluate_backstory

def analyze_results():
    # 1. Analyze results.csv
    try:
        results_df = pd.read_csv("results.csv")
        print("--- Analysis of results.csv ---")
        print(f"Total rows: {len(results_df)}")
        counts = results_df['Prediction'].value_counts()
        print("Prediction Counts:")
        print(counts.to_string())
        print("Note: Accuracy cannot be calculated for results.csv directly as distinct ground truth labels are not available for the test set.")
    except FileNotFoundError:
        print("results.csv not found.")

def evaluate_accuracy():
    # 2. Estimate Accuracy on train.csv
    print("\n--- Estimating Model Accuracy using train.csv ---")
    try:
        train_df = pd.read_csv("train.csv")
    except FileNotFoundError:
        print("train.csv not found.")
        return

    # Map labels to 0/1
    # consistent -> 1, contradict -> 0
    label_map = {'consistent': 1, 'contradict': 0}
    train_df['target'] = train_df['label'].map(label_map)

    # Use first 20 for calibration (as in main_pipeline) and the rest for evaluation.
    calib_df = train_df.head(20)
    eval_df = train_df.iloc[20:]

    print(f"Total training samples: {len(train_df)}")
    print(f"Using {len(calib_df)} samples for calibration and {len(eval_df)} samples for evaluation.")

    calib_scores = []
    print("Calibrating...")
    for idx, row in calib_df.iterrows():
        try:
            state = get_book_state(row['book_name'])
            # Threshold doesn't matter for fetching the raw score
            _, _, score = evaluate_backstory(state, row['content'], threshold=999)
            calib_scores.append(score)
        except Exception as e:
            print(f"Error in calibration row {idx}: {e}")

    if not calib_scores:
        print("Calibration failed.")
        return

    threshold = sum(calib_scores) / len(calib_scores)
    print(f"Calibrated Threshold: {threshold:.4f}")

    correct = 0
    total = 0

    print("Evaluating...")
    for idx, row in eval_df.iterrows():
        try:
            state = get_book_state(row['book_name'])
            pred, _, _ = evaluate_backstory(state, row['content'], threshold)
            
            if pred == row['target']:
                correct += 1
            total += 1
            
            if total % 10 == 0:
                 print(f"   Evaluated {total}/{len(eval_df)} samples...")
                 
        except Exception as e:
            print(f"Error in evaluation row {idx}: {e}")

    if total > 0:
        acc = correct / total
        print(f"\nModel Accuracy (on held-out train set): {acc:.2%}")
        print(f"Correct Matches: {correct}/{total}")
    else:
        print("No samples evaluated.")

if __name__ == "__main__":
    analyze_results()
    evaluate_accuracy()
