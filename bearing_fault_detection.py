"""
BEARING FAULT DETECTION - Simple Version
=========================================
A machine learning model to classify bearing faults using vibration signals.

Fault Types:
  - Normal: Healthy bearing
  - Inner Race: Defect on inner ring
  - Ball Fault: Defect on rolling element
  - Outer Race: Defect on outer ring

The model extracts simple features from vibration signals and uses 
Random Forest to classify them.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================================
# BASIC SETTINGS
# ============================================================================

# Sampling frequency and signal length
SAMPLE_RATE = 12000  # How many measurements per second (Hz)
SIGNAL_LENGTH = 1024  # Number of samples in each signal segment
RESULTS_DIR = Path("results")  # Where to save results
FAULT_TYPES = ["Normal", "Inner Race", "Ball Fault", "Outer Race"]  # Bearing fault types
RANDOM_SEED = 42  # For reproducible results


# ============================================================================
# STEP 1: GENERATE SYNTHETIC VIBRATION SIGNALS
# ============================================================================

def generate_signal(fault_type, rng):
    """
    Create a synthetic vibration signal for one bearing state.
    
    Each fault type has a different vibration pattern:
      - Normal: Smooth sine wave (healthy bearing rotates smoothly)
      - Inner Race: Sharp peaks (inner defect creates impacts)
      - Ball Fault: Modulated oscillations (rolling element defect)
      - Outer Race: Regular impacts (stationary outer ring has repeating hits)
    
    Parameters:
      fault_type: Type of bearing fault (string)
      rng: Random number generator
    
    Returns:
      signal: Array of vibration values
    """
    
    # Create time array for the signal
    time = np.linspace(0, SIGNAL_LENGTH / SAMPLE_RATE, SIGNAL_LENGTH)
    
    # Add random noise (simulates measurement noise in real data)
    noise = rng.normal(0, 0.15, SIGNAL_LENGTH)
    
    # Generate signal based on fault type
    if fault_type == "Normal":
        # Normal bearing: smooth rotation with small noise
        # Simple sine wave at 30 Hz
        signal = 0.4 * np.sin(2 * np.pi * 30 * time) + noise
        
    elif fault_type == "Inner Race":
        # Inner race fault: sharp impulses (impacts)
        signal = np.zeros(SIGNAL_LENGTH)
        # Create impulses every ~74 samples (spacing based on fault frequency)
        for i in range(0, SIGNAL_LENGTH, 74):
            # Create a sharp peak that quickly decays
            impulse_size = rng.uniform(1.5, 2.5)
            width = min(12, SIGNAL_LENGTH - i)
            decay = np.exp(-np.linspace(0, 5, width))
            signal[i:i+width] += impulse_size * decay
        signal = signal + noise
        
    elif fault_type == "Ball Fault":
        # Ball fault: amplitude-modulated signal
        # The amplitude changes slowly (modulation) while signal oscillates fast
        modulation = 0.5 * (1 + np.sin(2 * np.pi * 70 * time))  # Slow envelope
        carrier = np.sin(2 * np.pi * 500 * time)  # Fast oscillation
        signal = modulation * carrier + noise
        
    else:  # Outer Race
        # Outer race fault: regular periodic impacts
        signal = np.zeros(SIGNAL_LENGTH)
        # Create impulses every ~112 samples
        for i in range(0, SIGNAL_LENGTH, 112):
            # Create a sharp peak that decays
            impulse_size = rng.uniform(1.8, 3.0)
            width = min(14, SIGNAL_LENGTH - i)
            decay = np.exp(-np.linspace(0, 6, width))
            signal[i:i+width] += impulse_size * decay
        signal = signal + noise
    
    return signal


def load_data(samples_per_class=200):
    """
    Create dataset with synthetic vibration signals.
    
    Creates equal number of samples for each fault type to avoid bias.
    
    Parameters:
      samples_per_class: How many signal samples for each fault type
    
    Returns:
      X: Array of all signals (shape: n_samples × SIGNAL_LENGTH)
      y: Array of labels (0=Normal, 1=Inner Race, 2=Ball Fault, 3=Outer Race)
    """
    
    rng = np.random.default_rng(RANDOM_SEED)
    signals = []  # Will store all signals
    labels = []   # Will store corresponding labels
    
    # For each fault type
    for label_idx, fault_type in enumerate(FAULT_TYPES):
        # Create multiple samples of this fault type
        for _ in range(samples_per_class):
            # Generate signal
            sig = generate_signal(fault_type, rng)
            # Add extra noise for variety
            sig = sig + rng.normal(0, 0.2, SIGNAL_LENGTH)
            # Store signal and its label
            signals.append(sig)
            labels.append(label_idx)
    
    print(f"✓ Created {len(signals)} signals ({samples_per_class} per class)\n")
    return np.array(signals), np.array(labels)


# ============================================================================
# STEP 2: EXTRACT SIMPLE FEATURES FROM SIGNALS
# ============================================================================

def extract_features(signal):
    """
    Extract 3 simple features from a vibration signal.
    
    These features help distinguish between different fault types:
    
    1. RMS (Root Mean Square):
       - Average energy level of the signal
       - Higher values = stronger vibrations = more likely a fault
    
    2. Peak Value:
       - Maximum absolute value in the signal
       - High peaks indicate impulsive faults
    
    3. Standard Deviation:
       - How spread out the vibration values are
       - Faults tend to have high variation
    
    Parameters:
      signal: Array of vibration values
    
    Returns:
      features: Array of 3 feature values
    """
    
    # Feature 1: RMS (square root of mean of squared values)
    # This tells us the overall vibration energy
    rms = np.sqrt(np.mean(signal ** 2))
    
    # Feature 2: Peak value (maximum absolute amplitude)
    # This captures sharp impacts in the signal
    peak = np.max(np.abs(signal))
    
    # Feature 3: Standard deviation (how much values vary)
    # Faults create more variation in the signal
    std_dev = np.std(signal)
    
    return np.array([rms, peak, std_dev])


# Feature names for display
FEATURE_NAMES = ["RMS", "Peak", "Std Dev"]


def extract_all_features(X):
    """
    Extract features from all signals in the dataset.
    
    Parameters:
      X: Array of signals (shape: n_samples × SIGNAL_LENGTH)
    
    Returns:
      F: Feature matrix (shape: n_samples × 3)
    """
    
    print("Extracting features from all signals...")
    # Extract features for each signal
    features_list = []
    for signal in X:
        features = extract_features(signal)
        features_list.append(features)
    
    F = np.array(features_list)
    print(f"✓ Extracted features: {F.shape[0]} samples × {F.shape[1]} features\n")
    return F


# ============================================================================
# STEP 3: TRAIN THE MODEL
# ============================================================================

def train_model(F, y):
    """
    Train a Random Forest classifier to recognize bearing faults.
    
    Steps:
    1. Split data: 80% for training, 20% for testing
    2. Normalize features: Scale values to similar ranges (helps learning)
    3. Train: Random Forest learns patterns from training data
    
    Parameters:
      F: Feature matrix (n_samples × 3)
      y: Label array (0-3 for each fault type)
    
    Returns:
      model: Trained classifier
      scaler: Normalizer used (needed for new data)
      X_test: Test features (normalized)
      y_test: Test labels
    """
    
    print("Training the model...")
    
    # Step 1: Split data into training (80%) and testing (20%)
    # stratify=y ensures each split has similar proportions of each class
    X_train, X_test, y_train, y_test = train_test_split(
        F, y, 
        test_size=0.20,  # Use 20% for testing
        random_state=RANDOM_SEED,  # For reproducibility
        stratify=y  # Keep same proportions of each class
    )
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Testing samples: {len(X_test)}\n")
    
    # Step 2: Normalize features (scale to similar ranges)
    # This helps the model learn better
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # Learn scaling from training data
    X_test = scaler.transform(X_test)  # Apply same scaling to test data
    
    # Step 3: Create and train Random Forest classifier
    # n_estimators=100 means use 100 decision trees
    model = RandomForestClassifier(
        n_estimators=100,  # Number of trees in the forest
        random_state=RANDOM_SEED,  # For reproducibility
        n_jobs=-1  # Use all available CPU cores
    )
    model.fit(X_train, y_train)  # Learn from training data
    
    print("✓ Model trained successfully\n")
    return model, scaler, X_test, y_test


# ============================================================================
# STEP 4: EVALUATE THE MODEL
# ============================================================================

def evaluate_model(model, X_test, y_test):
    """
    Test the model and show how well it performs.
    
    Parameters:
      model: Trained classifier
      X_test: Test features
      y_test: Correct test labels
    
    Returns:
      Dictionary with predictions and accuracy
    """
    
    print("Evaluating model on test data...\n")
    
    # Make predictions on test data
    y_pred = model.predict(X_test)
    
    # Calculate accuracy (percentage of correct predictions)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Show accuracy
    print("=" * 40)
    print(f"TEST ACCURACY: {accuracy*100:.2f}%")
    print("=" * 40)
    print()
    
    # Show detailed report for each fault type
    print("Performance by Fault Type:")
    print("-" * 40)
    print(classification_report(y_test, y_pred, target_names=FAULT_TYPES))
    
    return {"accuracy": accuracy, "y_pred": y_pred, "y_true": y_test}


# ============================================================================
# STEP 5: CREATE SIMPLE PLOTS
# ============================================================================

def plot_confusion_matrix(results):
    """
    Create a confusion matrix plot to visualize model performance.
    
    The confusion matrix shows:
      - Rows: Actual fault type
      - Columns: What model predicted
      - Diagonal: Correct predictions (green)
      - Off-diagonal: Wrong predictions (red)
    
    Parameters:
      results: Dictionary with y_true and y_pred
    """
    
    # Calculate the confusion matrix
    # normalize='true' converts to percentages (0-1)
    cm = confusion_matrix(
        results["y_true"], 
        results["y_pred"], 
        normalize='true'
    )
    
    # Create a simple plot
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Draw the matrix as a colored grid
    im = ax.imshow(cm, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    
    # Add text values in each cell
    for i in range(len(FAULT_TYPES)):
        for j in range(len(FAULT_TYPES)):
            text = ax.text(j, i, f'{cm[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    # Label the axes
    ax.set_xticks(range(len(FAULT_TYPES)))
    ax.set_yticks(range(len(FAULT_TYPES)))
    ax.set_xticklabels(FAULT_TYPES, rotation=45, ha='right')
    ax.set_yticklabels(FAULT_TYPES)
    
    # Add axis labels
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(f"Confusion Matrix\nAccuracy: {results['accuracy']*100:.2f}%", 
                 fontsize=12, fontweight="bold")
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    # Save the plot
    path = RESULTS_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {path}")


def plot_feature_importance(model):
    """
    Create a bar plot showing which features are most important.
    
    The Random Forest model can tell us which features help it make decisions.
    Features with higher importance values are more useful for classification.
    
    Parameters:
      model: Trained Random Forest classifier
    """
    
    # Get feature importance scores from the model
    importances = model.feature_importances_
    
    # Sort features by importance
    sorted_indices = np.argsort(importances)
    sorted_features = [FEATURE_NAMES[i] for i in sorted_indices]
    sorted_importances = importances[sorted_indices]
    
    # Create a horizontal bar plot
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(sorted_features, sorted_importances, color='steelblue')
    
    # Add percentage labels on the bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{width*100:.1f}%', 
                ha='left', va='center', fontsize=10)
    
    # Labels and title
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title("Feature Importance in Random Forest", 
                 fontsize=12, fontweight="bold")
    
    # Add gridlines for easier reading
    ax.grid(True, axis='x', alpha=0.3, linestyle='--')
    ax.set_xlim(0, max(importances) * 1.2)
    
    plt.tight_layout()
    
    # Save the plot
    path = RESULTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {path}")


# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    """
    Main function that runs the entire bearing fault detection pipeline.
    
    Pipeline:
    1. Create dataset: Generate synthetic bearing vibration signals
    2. Extract features: Calculate RMS, Peak, and Std Dev for each signal
    3. Train model: Use Random Forest to learn bearing fault patterns
    4. Evaluate: Test model accuracy on unseen data
    5. Plot results: Visualize confusion matrix and feature importance
    """
    
    # Create results directory if it doesn't exist
    RESULTS_DIR.mkdir(exist_ok=True)
    
    print("\n" + "="*50)
    print("  BEARING FAULT DETECTION - SIMPLE VERSION")
    print("="*50 + "\n")
    
    # ========== STEP 1: CREATE DATA ==========
    print("STEP 1: GENERATING DATA")
    print("-" * 50)
    X, y = load_data(samples_per_class=200)
    print(f"Dataset size: {X.shape[0]} signals")
    print(f"Fault types: {', '.join(FAULT_TYPES)}\n")
    
    # ========== STEP 2: EXTRACT FEATURES ==========
    print("STEP 2: EXTRACTING FEATURES")
    print("-" * 50)
    F = extract_all_features(X)
    print(f"Features extracted: {F.shape[1]} per signal\n")
    
    # ========== STEP 3: TRAIN MODEL ==========
    print("STEP 3: TRAINING MODEL")
    print("-" * 50)
    model, scaler, X_test, y_test = train_model(F, y)
    
    # ========== STEP 4: EVALUATE ==========
    print("STEP 4: EVALUATING MODEL")
    print("-" * 50)
    results = evaluate_model(model, X_test, y_test)
    
    # ========== STEP 5: PLOT RESULTS ==========
    print("\nSTEP 5: CREATING PLOTS")
    print("-" * 50)
    plot_confusion_matrix(results)
    plot_feature_importance(model)
    
    print("\n" + "="*50)
    print("  DONE! Results saved to: results/")
    print("="*50 + "\n")


# Run the program if this file is executed directly
if __name__ == "__main__":
    main()
