#!/bin/bash
# Ink maps, pieces and curves of the training wells, by networks that did not see them. Without arguments: all sets.
# b12 has to be first; f1 .. f4 can run at the same time on other GPUs:  GPU=1 bash run/3_held_out.sh f3 f4
. "$(dirname "$0")/common.sh"
for s in ${@:-b12 f1 f2 f3 f4}; do
    if [ "$s" = b12 ]; then
        for name in r34_ink r34 cnx; do step networks.predict_maps network b12 $name b12_$name; done
        step networks.predict_maps mean b12_r34 b12_r34_ink b12_count
        step networks.predict_maps mean b12_cnx b12_count b12
        step pieces.classifier pair
        step pieces.classifier cnx
        step pieces.route b12
        step networks.predict_curves decoder b12 dec_cnx
        step networks.predict_curves tracer b12 trc_cnx
    else
        step networks.predict_maps network $s cnx_$s $s
        step pieces.route $s
        step networks.predict_curves decoder $s dec_$s
        step networks.predict_curves tracer $s trc_$s
        step networks.predict_curves tracer $s trc_${s}_10k --folder tracer_10k
    fi
done
