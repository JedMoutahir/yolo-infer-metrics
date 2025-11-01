# Ground Truth & Predictions Schema

## Ground truth file (JSON)
A dict mapping image filename -> list of boxes:

```json
{
  "img1.png": [
    {"bbox": [x1, y1, x2, y2], "cls": "object"},
    {"bbox": [x1, y1, x2, y2], "cls": "object"}
  ],
  "img2.png": []
}
```

## Predictions file (JSON)
Same keys, but predictions contain a score:

```json
{
  "img1.png": [
    {"bbox": [x1, y1, x2, y2], "score": 0.83, "cls": "object"}
  ]
}
```
Coordinates are pixel-space [x1,y1,x2,y2].

Class names are strings; this repo computes class-agnostic AP@0.5 by default.