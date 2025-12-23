import os
import torch
import torch.nn as nn
from tqdm import tqdm
import pandas as pd

from src.tokenizer import CharTokenizer
from src.dataloader_country import load_country_data, create_country_dataloaders
from src.model import TransformerClassifier


def evaluate(model, dataloader, criterion, device, num_classes=4):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total

    metrics = []
    for country_id in range(num_classes):
        actual_total = sum(1 for l in all_labels if l == country_id)
        predicted_total = sum(1 for p in all_preds if p == country_id)
        predicted_correct = sum(1 for p, l in zip(all_preds, all_labels) if p == country_id and l == country_id)
        predicted_wrong = predicted_total - predicted_correct
        missed = actual_total - predicted_correct
        country_accuracy = 100 * predicted_correct / actual_total if actual_total > 0 else 0

        metrics.append({
            'total': actual_total,
            'predicted_total': predicted_total,
            'predicted_wrong': predicted_wrong,
            'predicted_correct': predicted_correct,
            'missed': missed,
            'accuracy': country_accuracy
        })

    return avg_loss, accuracy, metrics


def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("MODEL SELECTION")
    print("=" * 60)

    df = pd.read_csv('models/training_log.csv')
    best_epoch = df.loc[df['test_acc'].idxmax()]['epoch']
    best_test_acc = df['test_acc'].max()

    print(f"\nBest model: Epoch {int(best_epoch)} with Test Accuracy: {best_test_acc:.2f}%")

    usernames, labels = load_country_data('dataset/usernames.csv')
    tokenizer = CharTokenizer.load('models/tokenizer.pkl')
    _, _, val_loader = create_country_dataloaders(usernames, labels, tokenizer, batch_size=64)

    model = TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_classes=4,
        embedding_dim=100
    ).to(DEVICE)

    best_model_path = f'models/model_epoch_{int(best_epoch):03d}.pth'
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    criterion = nn.CrossEntropyLoss()

    print("\n" + "=" * 60)
    print("VALIDATION EVALUATION")
    print("=" * 60)

    val_loss, val_acc, val_metrics = evaluate(model, val_loader, criterion, DEVICE)

    print(f"\nValidation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.2f}%")

    country_names = ['Indian', 'Arab', 'Slav', 'Usa']
    print(f"\n{'Country':<10s} {'Total':<8s} {'PredTotal':<12s} {'PredWrong':<12s} {'PredCorrect':<13s} {'Missed':<10s} {'Accuracy':<10s}")
    print("-" * 85)
    for i, country in enumerate(country_names):
        m = val_metrics[i]
        print(f"{country:<10s} {m['total']:<8d} {m['predicted_total']:<12d} {m['predicted_wrong']:<12d} {m['predicted_correct']:<13d} {m['missed']:<10d} {m['accuracy']:<10.2f}%")

    print("\nEvaluation complete.")
    print(f"Best model: {best_model_path}")
    print(f"Final validation accuracy: {val_acc:.2f}%")


if __name__ == '__main__':
    main()