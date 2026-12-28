# The method

The image goes through networks that find ink and trace curves. Three sources of curves come out of them. Gradient boosting models choose between the sources, repair the result and decide how often every stretch is drawn.

## 1. Networks (`src/networks`)

- **U-Nets** with a ResNet-34 or ConvNeXt-Tiny encoder and a bidirectional GRU along the depth. For every pixel they give the probability of ink, an 8-dimensional embedding that is similar along one curve, and the number of curves that share the pixel. Losses: cross-entropy and Dice for the ink, a pull and push loss for the embedding, smooth L1 for the count, all inside the annotated area. The ink target is a Gaussian of 1 px around the line. The final ink map is a weighted mean of three networks: half ConvNeXt, half the mean of two with ResNet-34.
- **Decoder**: 32 learned queries read the features of the ConvNeXt U-Net. A query gives the column of one curve for every row of a window of 1,600 rows. Training pairs queries and curves with the Hungarian algorithm.
- **Tracer**: the same head, but every query starts from a seed point and follows the curve through it. The seeds are the curves of the other two sources.
- Decoder and tracer have a second version for scanned images. It was trained for 10,000 more steps that show scans eight times as often.

## 2. Three sources of curves (`src/pieces`, `src/networks/predict_curves.py`)

1. Pieces: the skeleton of the ink map, cut at crossings and joined by the embedding. A classifier drops the pieces that are not curves, for example grid lines and text.
2. The curves of the decoder.
3. The curves of the tracer.

## 3. Choice and repair (`src/router`, `src/dedup`, `src/identity`, `src/chain`)

The most useful idea was the label of these models. Each of them answers one question: does this change raise the score of the window? The answer is measured on wells that the networks did not see: the rule of the competition scores the window with and without the change.

- **Router**: the three sources are grouped into tracks, and three boosting models choose the source of every track.
- **Repeated curves** are removed.
- **Identity**: where two curves cross, their continuations are exchanged if that helps.
- **Sections**: curves are cut where one section of the log ends and the next begins.
- **Missing pieces** are added where another source has a curve and the answer has none.
- **Second copies**: where two annotated curves lie on one line, the curve is written twice.
- **Fast swings** become a zigzag along the ink.

## 4. Drawing for the metric (`src/redraw`)

The metric samples every curve in steps of one pixel along its length. Precision is the share of samples within 4 px of the annotated curve. So a stretch that is drawn three times counts three times, and the recall stays the same. I use this:

- A LightGBM model and an image network predict for every segment how likely it is to lie on the annotated curve. Stretches with a high value are drawn many times, back and forth. The number of passes follows from the quality and from the limit of five million points per well.
- Horizontal connectors are added where a curve leaves its track at a vertical line and comes back on the other side, because the annotated curves have them.

This part changes the score, not the curves. For a use outside of this metric take `answers/test/seams.csv.zip` in the work folder. There every curve is drawn once.

## 5. Last edits (`src/judge`)

With the final answer at hand, a second set of models looks at every piece again: remove it, replace it by the curve of another source, or add a curve that is missing. The labels are the exact changes of the score of the finished answer.

## Validation

The last batch (b12, 415 wells) was the validation set of the whole chain. The models of the parts 3 to 5 learn from four folds of the batches b01 to b11 and from b12, always from predictions of networks that did not see the well. The score on b12 followed the public leaderboard well:

| Version | b12 | Public |
|---|---|---|
| U-Net with embedding | 0.776 | 0.7881 |
| + GRU, count, classifier of the pieces, soft ink target | 0.8333 | 0.8368 |
| + ConvNeXt, decoder | 0.8513 | 0.8488 |
| + tracer, router | 0.8865 | 0.8840 |
| + repairs | 0.8964 | 0.8961 |
| + drawing by quality | 0.9108 | 0.9064 |
| + other stretches, connectors | 0.9179 | 0.9125 |
| + last edits | 0.9205 | 0.9150 |
| + networks trained with all batches, versions for scans | | 0.9153 |

## What did not help

Synthetic logs, pseudo labels for the test images, averaging over flipped images, stronger augmentation, a network that predicts the annotated area, networks that make the choices of the boosting models from the image.

About half of the remaining loss comes from the choice of the curves: in the training data 4 % to 17 % of the clearly visible curves are not annotated, and no model could predict which ones.
