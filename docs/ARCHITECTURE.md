# LeadWise

## System architecture

```mermaid
flowchart TD
A[UCI release] --> B[Preparation]
B --> C[SQLite]
B --> D[Joblib pipeline]
C --> E[Streamlit]
D --> E
```

## Data flow

```mermaid
flowchart TD
A[Original CSV] --> B[Validation]
B --> C[Ordered split]
C --> D[Fit and compare]
D --> E[Holdout report]
```

## Database relationships

```mermaid
flowchart TD
A[Campaign row] -->B[Score for held-out row]
A --> C[Evaluation by period]
C --> D[Permutation diagnostics]
```

## Main algorithm

```mermaid
flowchart TD
A[Fit training pipelines] --> B[Rank validation leads]
B --> C{Best precision}
C --> D[Save winner]
C --> E[Retain comparison]
D --> F[Test evaluation]
E --> F
```

## User interaction

```mermaid
flowchart TD
A[Manager] --> B[Review evidence]
B --> C[Choose capacity]
C --> D[Inspect one row]
C --> E[Export CSV]
```

A pipeline learns one-hot encoding and numeric scaling from the earliest 24,712 rows. It compares two settings per model against a constant baseline on the next 8,238 rows. The top tenth by score determines the primary selection metric. Average precision and then lower Brier error break model ties. A seeded order breaks tied scores. The final 8,238 rows are held out. The fitted model remains frozen for comparability.
