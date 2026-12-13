# %% [markdown]
# Malicious vs benign websites - supervised learning lab
# Run cell by cell in VS Code (Shift+Enter) or the whole file top to bottom.

# %% 0. Imports - all in one place
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# %% 1. Load and look
websites = pd.read_csv('website.csv')   # relative path: keep the csv next to this file

print(type(websites), websites.shape)
print(websites.head())
print(websites.dtypes)
print(websites.isnull().sum())

# Target: 'Type' -> 0 = benign, 1 = malicious
print(websites['Type'].value_counts())

# %% 2. Collinearity - on the NUMERIC columns, before any get_dummies
corr = websites.drop(columns='Type').corr(numeric_only=True)

plt.figure(figsize=(12, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation of numeric features')
plt.tight_layout()
plt.show()

# %% 3. Remove collinear columns (|corr| > 0.90): one column per pair, then re-check
# Fill in after reading the heatmap, e.g.:
# websites = websites.drop(columns=['COLUMN_A'])

# %% 4. Missing values - on the whole table, so X and y stay aligned
missing_share = websites.isnull().mean()
print(missing_share[missing_share > 0])

websites = websites.drop(columns=missing_share[missing_share > 0.5].index)  # mostly empty columns
websites = websites.dropna()                                                 # remaining rows with gaps
print(websites.isnull().sum().sum(), 'missing values left')

# %% 5. Text columns - shrink them BEFORE get_dummies
# URL: unique per website -> no pattern to learn. Dates and state: not needed (lab instructions).
websites = websites.drop(columns=['URL', 'WHOIS_STATEPRO', 'WHOIS_REGDATE', 'WHOIS_UPDATED_DATE'])

# WHOIS_COUNTRY: one spelling per country, then keep the top 10
websites['WHOIS_COUNTRY'] = (
    websites['WHOIS_COUNTRY']
    .str.upper()
    .replace({'CYPRUS': 'CY', 'UNITED KINGDOM': 'GB', "[U'GB'; U'UK']": 'GB', 'UK': 'GB'})
)
top10 = websites['WHOIS_COUNTRY'].value_counts().head(10).index
websites['WHOIS_COUNTRY'] = websites['WHOIS_COUNTRY'].where(websites['WHOIS_COUNTRY'].isin(top10), 'OTHER')

# SERVER: only 4 groups
def server_group(name):
    name = str(name)
    for brand in ['Microsoft', 'Apache', 'nginx']:
        if brand.lower() in name.lower():
            return brand
    return 'Other'

websites['SERVER'] = websites['SERVER'].apply(server_group)
print(websites['SERVER'].value_counts())

# %% 6. Encode the few remaining text columns
website_dummy = pd.get_dummies(websites, columns=['CHARSET', 'SERVER', 'WHOIS_COUNTRY'], drop_first=True)
print(website_dummy.shape)
print(website_dummy.dtypes.value_counts())   # no 'object' left

# %% 7. X, y and split
X = website_dummy.drop(columns='Type')
y = website_dummy['Type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'Train: {X_train.shape}   Test: {X_test.shape}')