import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter


class CountryDataset(Dataset):
    def __init__(self, usernames, labels, tokenizer):
        self.usernames = usernames
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.usernames)

    def __getitem__(self, idx):
        username = self.usernames[idx]
        label = self.labels[idx]
        tokens = self.tokenizer.encode(username)

        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long),
            'username': username
        }


def load_country_data(csv_path: str):
    """
    0=Indian, 1=Arab, 2=Slav, 3=Usa
    """
    df = pd.read_csv(csv_path)
    usernames = []
    labels = []

    country_mapping = {
        'Indian': 0,
        'Arab': 1,
        'Slav': 2,
        'Usa': 3
    }

    for col in ['Indian', 'Arab', 'Slav', 'Usa']:
        if col in df.columns:
            users = df[col].dropna().astype(str).tolist()
            usernames.extend(users)
            labels.extend([country_mapping[col]] * len(users))

    print(f"\n📊 Country Classification Dataset:")
    print(f"   Total: {len(usernames)}")
    for country, idx in country_mapping.items():
        count = labels.count(idx)
        print(f"   {country}: {count} ({count / len(labels) * 100:.1f}%)")

    return usernames, labels


def create_country_dataloaders(usernames, labels, tokenizer, batch_size=64):
    """Train/Test/Val split: 70%/20%/10%"""
    X_train, X_temp, y_train, y_temp = train_test_split(
        usernames, labels,
        test_size=0.30,
        random_state=42,
        stratify=labels
    )

    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.333,
        random_state=42,
        stratify=y_temp
    )

    train_counts = Counter(y_train)
    test_counts = Counter(y_test)
    val_counts = Counter(y_val)

    country_names = ['Indian', 'Arab', 'Slav', 'Usa']

    print(f"\n✂️ Split: Train {len(X_train)} ({len(X_train) / len(usernames) * 100:.1f}%) | "
          f"Test {len(X_test)} ({len(X_test) / len(usernames) * 100:.1f}%) | "
          f"Val {len(X_val)} ({len(X_val) / len(usernames) * 100:.1f}%)")

    print(f"\n  Class distribution:")
    print(f"  {'Country':<10s} {'Train':<10s} {'Test':<10s} {'Val':<10s}")
    for i, country in enumerate(country_names):
        print(f"  {country:<10s} {train_counts[i]:<10d} {test_counts[i]:<10d} {val_counts[i]:<10d}")

    train_dataset = CountryDataset(X_train, y_train, tokenizer)
    test_dataset = CountryDataset(X_test, y_test, tokenizer)
    val_dataset = CountryDataset(X_val, y_val, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, test_loader, val_loader