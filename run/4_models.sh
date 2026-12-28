#!/bin/bash
# The models that turn the predictions into an answer, trained on the held-out predictions; and the answers for b12, which the last ones learn from.
. "$(dirname "$0")/common.sh"
FOLDS="f1 f2 f3 f4"

# which source draws a curve
step router.tracks b12
for f in $FOLDS; do step router.tracks $f v1; step router.tracks $f v2; done
step router.route fit

# repeated curves
for s in b12 $FOLDS; do step dedup.features $s v1; done
step dedup.features b12 v2
step dedup.models
for s in b12 f1 f2 f4; do step dedup.apply $s v1; done
step dedup.apply b12 v2

# curves that change onto another line
for s in b12 f1 f2 f4; do step identity.models table $s; done
step identity.models fit
step identity.apply b12

# sections of the log, missing pieces, second copies, fast swings
step chain.sections
step chain.lines b12
step chain.seams fit
step chain.seams b12
step chain.copies fit
step chain.copies b12
for s in b12 $FOLDS; do step chain.fill $s; done

# quality of every segment, connectors
step redraw.critic crops
for k in 0 1 2 3 4 all; do step redraw.critic train $k; done
for s in b12 $FOLDS; do step redraw.critic score $s filled; done
step redraw.rating fit
for s in b12 $FOLDS; do step redraw.rating $s filled; done
step redraw.connectors

# last edits: removals, swaps, additions
for s in b12 $FOLDS; do step judge.versions $s; done
step judge.removal fit
step judge.removal b12
step judge.trials fit
step judge.trials b12
for s in b12 $FOLDS; do
    for t in swap second add; do step redraw.critic score $s $t; step redraw.rating $s $t; done
    step judge.evidence $s
done
step judge.decide fit
