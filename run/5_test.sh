#!/bin/bash
# From the images of the test wells to submission.csv.zip
. "$(dirname "$0")/common.sh"
for name in r34_ink r34_all cnx_all; do step networks.predict_maps network test $name test_$name; done
step networks.predict_maps mean test_r34_all test_r34_ink test_count
step networks.predict_maps mean test_cnx_all test_count test
step pieces.route test
step networks.predict_curves decoder test dec_all --scan dec_all_scan
step networks.predict_curves tracer test trc_all --scan trc_all_scan
step router.tracks test
step router.route test
step dedup.features test v2
step dedup.apply test v2
step identity.apply test
step chain.lines test
step chain.seams test
step chain.copies test
step chain.fill test
step redraw.critic score test filled
step redraw.rating test filled
step judge.versions test
step judge.removal test
step judge.trials test
for t in swap second add; do step redraw.critic score test $t; step redraw.rating test $t; done
step judge.evidence test
step judge.decide test
step redraw.critic score test edited
step redraw.rating test edited
step redraw.finish
echo "$ROGII_WORK/submission.csv.zip"
