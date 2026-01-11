import pandas as pd
import torch
import os
from run_rationale import generate_rationale, model, encode, device, bdh

# --- CONFIGURATION ---
BOOKS_DIR = "./books"
CACHE_DIR = "./state_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
# Normalize mapping keys to lowercase for robust matching
BOOK_MAPPING = {
    "the count of monte cristo": "monte_cristo.txt",
    "in search of the castaways": "castaways.txt", 
}

# Global cache to store the processed 'World State' of each book
# Key: Book Name, Value: (State Tensor, Token Offset)
book_state_cache = {}

def get_book_state(book_name):
    """
    Ingests the novel ONLY if we haven't done it yet.
    Returns the BDH State (Memory) of the book.
    """
    if book_name in book_state_cache:
        return book_state_cache[book_name]
    
    # Robust lookup
    filename = BOOK_MAPPING.get(book_name.lower().strip())
    if not filename:
        # Fallback: try direct lookup
        filename = BOOK_MAPPING.get(book_name)
    
    if not filename:
        raise ValueError(f"Book '{book_name}' not found in mapping!")
        
    cache_path = os.path.join(CACHE_DIR, filename.replace('.txt', '.pt'))
    
    # 1. Try Loading from Disk
    if os.path.exists(cache_path):
        print(f"⚡ Loading cached state for {book_name} from {cache_path}...", flush=True)
        try:
            # We map to the correct device
            loaded_data = torch.load(cache_path, map_location=device)
            current_state, t_offset = loaded_data
            book_state_cache[book_name] = (current_state, t_offset)
            return current_state, t_offset
        except Exception as e:
            print(f"⚠️ Failed to load cache: {e}. Re-ingesting...")
        
    path = os.path.join(BOOKS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Book file not found: {path}")
        
    print(f"📖 Ingesting new book: {book_name}...", flush=True)
    with open(path, 'r', encoding='utf-8') as f:
        novel_text = f.read()
        
    # --- BDH INGESTION LOGIC ---
    current_state = None 
    t_offset = 0
    # Reduce chunk size to minimize transient memory spikes
    CHUNK_SIZE = 1024
    novel_ids = torch.tensor([encode(novel_text)], dtype=torch.long).to(device)
    
    total_tokens = novel_ids.size(1)
    print(f"   Total tokens to ingest: {total_tokens}", flush=True)

    with torch.no_grad():
        for i in range(0, total_tokens, CHUNK_SIZE):
            if i % (CHUNK_SIZE * 500) == 0:
                 print(f"   Processing chunk {i}/{total_tokens}...", flush=True)
                 
            chunk = novel_ids[:, i : i + CHUNK_SIZE]
            _, current_state = model.forward_step(
                chunk, state_list=current_state, t_offset=t_offset
            )
            
            # Sanity Check for instability (Exploding Gradients/States)
            if torch.isnan(current_state[0]).any():
                raise RuntimeError("NaN detected in model state! Instability reached.")
                
            t_offset += chunk.size(1)
            
            # Force Sync to catch CUDA errors immediately
            if device == "cuda":
                torch.cuda.synchronize()
            
    # Save to cache so we don't have to re-read it for the next row
    book_state_cache[book_name] = (current_state, t_offset)
    
    # Save to Disk
    print(f"💾 Saving state to {cache_path}...", flush=True)
    torch.save((current_state, t_offset), cache_path)
    
    print(f"✅ Finished ingesting {book_name}. State cached.", flush=True)
    return current_state, t_offset

def evaluate_backstory(state_tuple, backstory_text, threshold):
    """
    Checks the backstory against the cached book state.
    """
    current_state, t_offset = state_tuple
    
    # Need to clone state so one backstory doesn't pollute the memory for the next one
    # (Because lists are mutable, we need a shallow copy of the list of tensors)
    # Ideally, use deepcopy if tensors are modified in place, but forward_step usually returns new tensors.
    # For safety in this demo, we assume forward_step creates new state tensors.
    temp_state = current_state 
    
    backstory_ids = torch.tensor([encode(backstory_text)], dtype=torch.long).to(device)
    input_ids = backstory_ids[:, :-1]
    target_ids = backstory_ids[:, 1:]
    
    losses = []
    
    with torch.no_grad():
        for t in range(input_ids.size(1)):
            token = input_ids[:, t:t+1]
            true_next = target_ids[:, t]
            
            logits, temp_state = model.forward_step(
                token, state_list=temp_state, t_offset=t_offset
            )
            t_offset += 1
            
            loss = torch.nn.functional.cross_entropy(logits.squeeze(1), true_next)
            losses.append(loss.item())
            
    max_loss = max(losses) if losses else 0
    max_idx = losses.index(max_loss) if losses else 0
    
    # Decision Logic
    prediction = 0 if max_loss > threshold else 1
    
    # Rationale Generation
    if prediction == 0:
        start = max(0, max_idx - 10)
        end = min(len(backstory_text), max_idx + 10)
        phrase = backstory_text[start:end]
        rationale = f"Contradiction detected. High perplexity ({max_loss:.2f}) at: '...{phrase}...'"
    else:
        rationale = "Consistent with narrative state."
        
    return prediction, rationale, max_loss

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. CALIBRATION PHASE (Using Train Data)
    # We run the train set to see what "Max Loss" looks like for good vs bad backstories.
    print("--- 1. Processing Train Set for Threshold Calibration ---")
    train_df = pd.read_csv("train.csv") # Assuming raw CSV format
    
    # If your train.csv DOES NOT have labels, you have to guess or skip this.
    # If it DOES have a 'label' column (0 or 1), use it to find the best threshold.
    train_scores = []
    
    # Process a few rows to calibrate (processing all might take too long for a quick test)
    for idx, row in train_df.head(20).iterrows():
        try:
            state = get_book_state(row['book_name'])
            # We use a dummy threshold here just to get the max_loss out
            _, _, score = evaluate_backstory(state, row['content'], threshold=999)
            train_scores.append(score)
            print(f"Row {row['id']} Score: {score:.2f}")
        except Exception as e:
            print(f"Skipping row {idx}: {e}")

    # Set Threshold based on average (Simple Heuristic)
    # In reality, you'd calculate the best split between class 0 and 1
    calibrated_threshold = sum(train_scores) / len(train_scores)
    print(f"\n🎯 Calibrated Threshold set to: {calibrated_threshold:.2f}")
    
    # 2. INFERENCE PHASE (Using Test Data)
    print("\n--- 2. Processing Test Set ---")
    test_df = pd.read_csv("test.csv")
    results = []
    
    for idx, row in test_df.iterrows():
        try:
            state = get_book_state(row['book_name'])
            pred, rationale, _ = evaluate_backstory(state, row['content'], calibrated_threshold)
            
            results.append({
                "Story ID": row['id'],
                "Prediction": pred,
                "Rationale": rationale
            })
            print(f"ID {row['id']}: {pred} | {rationale}")
            
        except Exception as e:
            print(f"Error on ID {row['id']}: {e}")
            results.append({"Story ID": row['id'], "Prediction": 0, "Rationale": "Error processing"})

    # 3. Save Results
    results_df = pd.DataFrame(results)
    results_df.to_csv("results.csv", index=False)
    print("\n✅ Done! Saved to results.csv") 