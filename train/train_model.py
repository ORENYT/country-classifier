import sys
import os
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.tokenizer import CharTokenizer
from src.dataloader_country import load_country_data, create_country_dataloaders
from src.model import TransformerClassifier


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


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
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"🖥️  Device: {DEVICE}")

    print("\n" + "=" * 60)
    print("LOADING DATA - COUNTRY CLASSIFICATION")
    print("=" * 60)
    usernames, labels = load_country_data('dataset/usernames.csv')

    tokenizer = CharTokenizer.load('models/tokenizer.pkl')

    train_loader, test_loader, val_loader = create_country_dataloaders(
        usernames, labels, tokenizer, batch_size=BATCH_SIZE
    )

    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)
    model = TransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_classes=4,
        embedding_dim=100
    ).to(DEVICE)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    os.makedirs('models', exist_ok=True)

    log_file = 'models/training_log.csv'
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'test_loss', 'test_acc'])

    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    country_names = ['Indian', 'Arab', 'Slav', 'Usa']

    for epoch in range(EPOCHS):
        print(f"\n📅 Epoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc, test_metrics = evaluate(model, test_loader, criterion, DEVICE)

        print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.2f}%")

        print(f"\n  {'Country':<10s} {'Total':<8s} {'PredTotal':<12s} {'PredWrong':<12s} {'PredCorrect':<13s} {'Missed':<10s} {'Accuracy':<10s}")
        print("  " + "-" * 85)
        for i, country in enumerate(country_names):
            m = test_metrics[i]
            print(f"  {country:<10s} {m['total']:<8d} {m['predicted_total']:<12d} {m['predicted_wrong']:<12d} {m['predicted_correct']:<13d} {m['missed']:<10d} {m['accuracy']:<10.2f}%")

        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, train_loss, train_acc, test_loss, test_acc])

        model_path = f'models/model_epoch_{epoch + 1:03d}.pth'
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc
        }, model_path)
        print(f"\n  💾 Saved: {model_path}")

    print("\n✅ Training complete! All models saved")
    print(f"📊 Training log saved to: {log_file}")


if __name__ == '__main__':
    main()