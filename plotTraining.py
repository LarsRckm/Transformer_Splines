import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

def plot_training_results(epoch=0, results_dir="results_train"):
    """
    Lädt und visualisiert die Trainingsergebnisse einer bestimmten Epoche.
    
    Args:
        epoch: Epochennummer (default: 0)
        results_dir: Verzeichnis mit den Ergebnissen (default: "results_train")
    """
    # Lade die CSV-Datei
    csv_path = Path(results_dir) / f"train_epoch_{epoch}.csv"
    
    if not csv_path.exists():
        print(f"Fehler: Datei {csv_path} nicht gefunden!")
        return
    
    df = pd.read_csv(csv_path)
    
    # Extrahiere Metadaten
    min_value = df.loc[0, "min_value"]
    div_term = df.loc[0, "div_term"]
    noise_std = df.loc[0, "noise_std"]
    
    # Extrahiere Zeitreihen
    mask = df["mask"].values  # 1 = fehlend/maskiert, 0 = vorhanden
    noise = df["noise"].values  # Verrauschte Zeitreihe (denormalisiert)
    groundTruth = df["groundTruth"].values  # Ground Truth (denormalisiert)
    prediction = df["prediction"].values  # Vorhersage (denormalisiert)
    
    # Berechne noise_removed durch Anwendung der Maske
    # Wo Maske = 1 (fehlend), setze auf NaN für bessere Visualisierung
    noise_removed = noise.copy()
    noise_removed[mask == 1] = np.nan
    
    # Erstelle x-Achse (Zeitpunkte)
    x = np.arange(len(groundTruth))
    
    # Finde maskierte Bereiche für axvspan
    masked_regions = []
    in_masked_region = False
    start_idx = None
    
    for i in range(len(mask)):
        if mask[i] == 1 and not in_masked_region:
            # Start eines maskierten Bereichs
            start_idx = i
            in_masked_region = True
        elif mask[i] == 0 and in_masked_region:
            # Ende eines maskierten Bereichs
            masked_regions.append((start_idx, i-1))
            in_masked_region = False
    
    # Falls der letzte Bereich bis zum Ende geht
    if in_masked_region:
        masked_regions.append((start_idx, len(mask)-1))
    
    # Erstelle Figure mit neuem Layout
    # 2 Zeilen, 2 Spalten: ax2 und ax3 links, ax4 rechts über beide Zeilen
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    ax2 = fig.add_subplot(gs[0, 0])  # Oben links
    ax3 = fig.add_subplot(gs[1, 0])  # Unten links
    ax4 = fig.add_subplot(gs[:, 1])  # Rechts, über beide Zeilen
    
    fig.suptitle(f'Training Results - Epoch {epoch}', fontsize=16, fontweight='bold')
    
    # Plot 1 (ax2): Fehleranalyse
    error = prediction - groundTruth
    ax2.plot(x, error, 'purple', linewidth=1.5, label='Prediction Error')
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.fill_between(x, 0, error, alpha=0.3, color='purple')
    
    # Markiere maskierte Bereiche
    for start, end in masked_regions:
        ax2.axvspan(start, end, alpha=0.2, color='orange', label='Masked Region' if start == masked_regions[0][0] else '')
    
    ax2.set_xlabel('Time Step', fontsize=12)
    ax2.set_ylabel('Error', fontsize=12)
    ax2.set_title('Prediction Error (Prediction - Ground Truth)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Statistiken zum Error
    mse = np.mean(error**2)
    mae = np.mean(np.abs(error))
    max_error = np.max(np.abs(error))
    ax2.text(0.02, 0.98, f'MSE: {mse:.2f}\nMAE: {mae:.2f}\nMax Error: {max_error:.2f}',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 2 (ax3): Vergleich mit/ohne Maske
    ax3.plot(x, groundTruth, 'g-', label='Ground Truth', linewidth=2, alpha=0.8)
    ax3.plot(x, prediction, 'r--', label='Prediction', linewidth=2, alpha=0.8)
    ax3.scatter(x, noise_removed, c='orange', s=10, alpha=0.5, label='Masked Noisy Input')
    
    # Markiere maskierte Bereiche
    for start, end in masked_regions:
        ax3.axvspan(start, end, alpha=0.2, color='orange', label='Masked Region' if start == masked_regions[0][0] else '')
    
    ax3.set_xlabel('Time Step', fontsize=12)
    ax3.set_ylabel('Value', fontsize=12)
    ax3.set_title('Prediction with Masked Input', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 3 (ax4): Scatter Plot - Prediction vs Ground Truth
    ax4.scatter(groundTruth, prediction, alpha=0.5, s=20, c=x, cmap='viridis')
    
    # Perfekte Vorhersage Linie
    min_val = min(groundTruth.min(), prediction.min())
    max_val = max(groundTruth.max(), prediction.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax4.set_xlabel('Ground Truth', fontsize=12)
    ax4.set_ylabel('Prediction', fontsize=12)
    ax4.set_title('Prediction vs Ground Truth Scatter', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.axis('equal')
    
    # R² Score berechnen
    ss_res = np.sum((groundTruth - prediction)**2)
    ss_tot = np.sum((groundTruth - np.mean(groundTruth))**2)
    r2 = 1 - (ss_res / ss_tot)
    ax4.text(0.02, 0.98, f'R² Score: {r2:.4f}',
             transform=ax4.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    
    # Speichere Plot
    output_path = Path(results_dir) / f"training_plot_epoch_{epoch}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot gespeichert: {output_path}")
    
    plt.show()
    
    # Drucke Statistiken
    print("\n" + "="*60)
    print(f"STATISTIKEN FÜR EPOCH {epoch}")
    print("="*60)
    print(f"Metadaten:")
    print(f"  - Min Value: {min_value:.4f}")
    print(f"  - Div Term: {div_term:.4f}")
    print(f"  - Noise Std: {noise_std:.4f}")
    print(f"\nFehlermetriken:")
    print(f"  - MSE (Mean Squared Error): {mse:.4f}")
    print(f"  - MAE (Mean Absolute Error): {mae:.4f}")
    print(f"  - Max Absolute Error: {max_error:.4f}")
    print(f"  - R² Score: {r2:.4f}")
    print("="*60 + "\n")


def plot_multiple_epochs(epochs, results_dir="results_train"):
    """
    Vergleicht die Vorhersagen über mehrere Epochen.
    
    Args:
        epochs: Liste von Epochennummern
        results_dir: Verzeichnis mit den Ergebnissen
    """
    fig, axes = plt.subplots(len(epochs), 1, figsize=(14, 4*len(epochs)))
    if len(epochs) == 1:
        axes = [axes]
    
    fig.suptitle('Training Progress Across Epochs', fontsize=16, fontweight='bold')
    
    for idx, epoch in enumerate(epochs):
        csv_path = Path(results_dir) / f"train_epoch_{epoch}.csv"
        
        if not csv_path.exists():
            print(f"Warnung: Datei {csv_path} nicht gefunden, überspringe Epoch {epoch}")
            continue
        
        df = pd.read_csv(csv_path)
        groundTruth = df["groundTruth"].values
        prediction = df["prediction"].values
        x = np.arange(len(groundTruth))
        
        # MSE berechnen
        mse = np.mean((prediction - groundTruth)**2)
        
        ax = axes[idx]
        ax.plot(x, groundTruth, 'g-', label='Ground Truth', linewidth=2, alpha=0.8)
        ax.plot(x, prediction, 'r--', label='Prediction', linewidth=2, alpha=0.8)
        ax.set_xlabel('Time Step', fontsize=11)
        ax.set_ylabel('Value', fontsize=11)
        ax.set_title(f'Epoch {epoch} (MSE: {mse:.2f})', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(results_dir) / "training_progress_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Vergleichsplot gespeichert: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    # Beispiel: Visualisiere Epoch 0
    plot_training_results(epoch=0)
    
    # Beispiel: Vergleiche mehrere Epochen (falls vorhanden)
    # Finde alle verfügbaren Epochen
    results_dir = Path("results_train")
    if results_dir.exists():
        epoch_files = sorted(results_dir.glob("train_epoch_*.csv"))
        available_epochs = [int(f.stem.split('_')[-1]) for f in epoch_files]
        
        if len(available_epochs) > 1:
            # Zeige bis zu 5 Epochen
            epochs_to_plot = available_epochs[:min(5, len(available_epochs))]
            print(f"\nVerfügbare Epochen: {available_epochs}")
            print(f"Plotte Epochen: {epochs_to_plot}\n")
            plot_multiple_epochs(epochs_to_plot)
        else:
            print(f"\nNur eine Epoche gefunden: {available_epochs}")
    else:
        print(f"Verzeichnis {results_dir} nicht gefunden!")
