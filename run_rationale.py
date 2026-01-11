import torch
import torch.nn.functional as F
import bdh
import os

# --- Configuration ---
device = "cuda" if torch.cuda.is_available() else "cpu"
# Ensure these match the config used in train.py or your checkpoint
config = bdh.BDHConfig() 
config.n_layer = 6  # Example: Adjust if you changed train.py
config.n_embd = 256 

# --- Load Model ---
model = bdh.BDH(config).to(device)
# If you have a trained model, load it here:
# model.load_state_dict(torch.load("bdh_model.pth"))
model.eval()

# --- Dummy Tokenizer (Replace with your actual tokenizer) ---
# For the hackathon, you likely used a standard tokenizer (e.g. GPT-2/BERT)
# or a char-level one like in train.py.
def encode(text):
    return [ord(c) % 256 for c in text] # Simple ASCII mod for demo
def decode(ids):
    return "".join([chr(i) for i in ids])

def generate_rationale(novel_text, backstory_text):
    print("1. Ingesting Novel (Building World State)...")
    
    # Reset State
    current_state = None 
    t_offset = 0
    
    # Process Novel in chunks (Simulates reading long context)
    CHUNK_SIZE = 512
    novel_ids = torch.tensor([encode(novel_text)], dtype=torch.long).to(device)
    
    with torch.no_grad():
        for i in range(0, novel_ids.size(1), CHUNK_SIZE):
            chunk = novel_ids[:, i : i + CHUNK_SIZE]
            
            # Use the RECURRENT step. 
            # We discard logits; we only care about 'current_state' (rho)
            _, current_state = model.forward_step(
                chunk, state_list=current_state, t_offset=t_offset
            )
            t_offset += chunk.size(1)
            
    print(f"   Novel ingested. Final state size: {len(current_state)} layers.")

    print("2. Checking Backstory Consistency...")
    
    # Prepare Backstory
    # We prepend the LAST part of the novel or just rely on the 'current_state' 
    # to provide context. The state contains the memory.
    backstory_ids = torch.tensor([encode(backstory_text)], dtype=torch.long).to(device)
    
    # We want to check how SURPRISED the model is by the backstory.
    # We feed the backstory token-by-token (or in one go if short) 
    # utilizing the 'current_state' as the context.
    
    # Note: To get pure "next token prediction" loss relative to the state:
    # We can't easily use 'get_token_losses' because that uses parallel forward 
    # which starts from zero state. We must use recurrent forward here too.
    
    input_ids = backstory_ids[:, :-1]
    target_ids = backstory_ids[:, 1:]
    
    losses = []
    
    with torch.no_grad():
        # Step through backstory
        # We perform 'teacher forcing': feed actual token, see probability of next
        for t in range(input_ids.size(1)):
            token = input_ids[:, t:t+1]
            true_next = target_ids[:, t]
            
            # Predict
            logits, current_state = model.forward_step(
                token, state_list=current_state, t_offset=t_offset
            )
            t_offset += 1
            
            # Calculate loss
            # logits: (B, 1, vocab)
            loss = F.cross_entropy(logits.squeeze(1), true_next)
            losses.append(loss.item())

    # --- Analysis & Rationale ---
    avg_loss = sum(losses) / len(losses)
    max_loss = max(losses)
    max_idx = losses.index(max_loss)
    
    print(f"   Average Loss: {avg_loss:.4f}")
    print(f"   Max Loss (Spike): {max_loss:.4f} at token index {max_idx}")
    
    # Tune this threshold based on your training data!
    THRESHOLD = 5.0 
    
    if max_loss > THRESHOLD:
        # Reconstruct the phrase around the spike
        start = max(0, max_idx - 10)
        end = min(len(backstory_text), max_idx + 10)
        phrase = backstory_text[start:end]
        
        rationale = (
            f"Proposed backstory contradicts later actions. "
            f"High model perplexity detected at phrase '...{phrase}...'"
        )
        prediction = 0 # Inconsistent
    else:
        rationale = "Backstory is consistent with the accumulated narrative constraints."
        prediction = 1 # Consistent

    return prediction, rationale

# --- Example Usage ---
if __name__ == "__main__":
    # Dummy data for testing
    novel_dummy = "The hero, John, had a lifelong fear of water. He never swam. " * 500
    backstory_inconsistent = "John grew up as a competitive swimmer winning many medals."
    backstory_consistent = "John avoided the ocean and preferred hiking in the mountains."
    
    print("\n--- TEST 1: Inconsistent ---")
    pred, rat = generate_rationale(novel_dummy, backstory_inconsistent)
    print(f"Prediction: {pred}\nRationale: {rat}")
    
    print("\n--- TEST 2: Consistent ---")
    pred, rat = generate_rationale(novel_dummy, backstory_consistent)
    print(f"Prediction: {pred}\nRationale: {rat}")