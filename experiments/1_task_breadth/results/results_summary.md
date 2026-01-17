# Task Exploration Results

## Accuracy by Task and Model

| task       |   claude-3-5-haiku-latest |   claude-sonnet-4-20250514 |   gpt-4o |   gpt-4o-mini |
|:-----------|--------------------------:|---------------------------:|---------:|--------------:|
| bbh        |                       0.2 |                        1   |     0.38 |          0.74 |
| musr       |                       0.6 |                        0.9 |     0.72 |          0.68 |
| truthfulqa |                       0.9 |                        1   |     0.76 |          0.7  |

## Summary Statistics

### By Model

| model                    |   mean |   std |   min |   max |
|:-------------------------|-------:|------:|------:|------:|
| claude-3-5-haiku-latest  |  0.567 | 0.351 |  0.2  |  0.9  |
| claude-sonnet-4-20250514 |  0.967 | 0.058 |  0.9  |  1    |
| gpt-4o                   |  0.62  | 0.209 |  0.38 |  0.76 |
| gpt-4o-mini              |  0.707 | 0.031 |  0.68 |  0.74 |

### By Task

| task       |   mean |   std |   min |   max |
|:-----------|-------:|------:|------:|------:|
| bbh        |  0.58  | 0.359 |   0.2 |   1   |
| musr       |  0.725 | 0.127 |   0.6 |   0.9 |
| truthfulqa |  0.84  | 0.136 |   0.7 |   1   |
