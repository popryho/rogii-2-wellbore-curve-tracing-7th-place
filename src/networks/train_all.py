"""Trains the 46 networks, each one after the networks that it starts from.

    GPUS="0 1" python -m networks.train_all [NAME ...]    one training at a time on every GPU; --dry only prints the commands

A network with a file models/NAME.pt is finished. A stopped training continues from its last saved state. Logs: logs/NAME.log

r34_*, cnx*     U-Nets with a ResNet-34 or ConvNeXt-tiny encoder: ink, embedding of the curve and number of curves for every pixel
dec_*, trc_*    decoder and tracer on the features of a U-Net
*_all           trained with all batches, for the test set; *_scan: continued with more scanned images
*_f1 .. *_f4    trained without the batches of a fold, for the curves on which the models of the later steps are trained
the others      trained without b12, for the validation batch"""
import argparse
import os
import subprocess
import sys
import threading

from common import FOLDS, HELD_OUT, WORK
from networks.unet import model_file

B03, B11, B12 = (",".join(f"b{k:02d}" for k in range(1, n + 1)) for n in (3, 11, 12))
RESNET = dict(rnn=0, count=0, lr=6e-4, eval_every=1000, n_val=192, keep_best=1)  # the first two: plain U-Nets
CONVNEXT = dict(encoder="tu-convnext_tiny", soft_sigma=1, steps=40000, seed=1)
UNETS = dict(
    r34_ink=dict(RESNET, parts=B11, emb_dim=0, steps=15000),
    r34_emb=dict(RESNET, parts=B11, init="r34_ink"),
    r34_rnn=dict(parts=B11, init="r34_emb"),
    r34_soft=dict(parts=B11, init="r34_rnn", soft_sigma=1, steps=6000, lr=2e-4, seed=1),
    r34=dict(parts=B11, init="r34_rnn", soft_sigma=1, lr=2e-4, seed=1),
    r34_rnn_all=dict(parts=B12, init="r34_emb"),
    r34_all=dict(parts=B12, init="r34_rnn_all", soft_sigma=1, lr=2e-4, seed=1),
    cnx=dict(CONVNEXT, parts=B11),
    cnx_all=dict(CONVNEXT, parts=B12))
FIRST = dict(freeze=1, lr=2e-4, warm=250)  # new head on a fixed U-Net
HALF = dict(lr=5e-5, unet_lr=1.5e-5)
SCANS = dict(HALF, freeze=0, warm=200, seed=2, oversample="bw_scan:8,pal24_scan:8,pal_scanB:8,pal_other:8,gray:8")
DECODERS = dict(
    dec_r34_a=dict(FIRST, unet="r34_soft", parts=B03, steps=4000, hflip=0),
    dec_r34_b=dict(unet="r34_soft", init="dec_r34_a", parts=B03, steps=3000, warm=200),
    dec_r34=dict(unet="r34_soft", init="dec_r34_b", parts=B11, steps=20000),
    dec_cnx_a=dict(unet="cnx", init="dec_r34", parts=B11, steps=20000),
    dec_cnx=dict(unet="cnx", init="dec_cnx_a", parts=B11, steps=10000),
    dec_all_a=dict(unet="cnx_all", init="dec_cnx_a", parts=B12, steps=20000),
    dec_all=dict(unet="cnx_all", init="dec_all_a", parts=B12, steps=10000),
    dec_all_scan=dict(SCANS, unet="cnx_all", init="dec_all", parts=B12, steps=10000))
TRACERS = dict(
    trc_cnx_a=dict(unet="cnx", init="dec_cnx", parts=B11, steps=40000, seed=1),
    trc_cnx=dict(HALF, unet="cnx", init="trc_cnx_a", parts=B11, steps=40000, seed=2),
    trc_all_a=dict(unet="cnx_all", init="dec_all", parts=B12, steps=40000, seed=1),
    trc_all=dict(HALF, unet="cnx_all", init="trc_all_a", parts=B12, steps=40000, seed=2),
    trc_all_scan=dict(SCANS, unet="cnx_all", init="trc_all", parts=B12, steps=10000))
for f in FOLDS:
    held = HELD_OUT[f] + ["b12"] * (f == "f4")
    rest = ",".join(b for b in B12.split(",") if b not in held)
    UNETS[f"cnx_{f}"] = dict(CONVNEXT, parts=rest, val_parts=",".join(held), grad_ckpt=1)
    DECODERS[f"dec_{f}_a"] = dict(FIRST, unet=f"cnx_{f}", parts=rest, steps=5000)
    DECODERS[f"dec_{f}"] = dict(unet=f"cnx_{f}", init=f"dec_{f}_a", parts=rest, steps=25000)
    TRACERS[f"trc_{f}_10k"] = dict(unet=f"cnx_{f}", init=f"dec_{f}", parts=rest, steps=10000)
    TRACERS[f"trc_{f}_a"] = dict(unet=f"cnx_{f}", init=f"dec_{f}", parts=rest, steps=40000, seed=1)
    TRACERS[f"trc_{f}"] = dict(HALF, unet=f"cnx_{f}", init=f"trc_{f}_a", parts=rest, steps=40000, seed=2)
NETWORKS = {**UNETS, **DECODERS, **TRACERS}


def command(name):
    program = ["networks.train_unet"] if name in UNETS else ["networks.train_curves", "--kind", "decoder" if name in DECODERS else "tracer"]
    return ["-m", *program, "--name", name, *(str(v) for k, value in NETWORKS[name].items() for v in (f"--{k}", value))]


def finished(name):
    return os.path.exists(model_file(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(NETWORKS))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    parents = {n: [NETWORKS[n][k] for k in ("unet", "init") if k in NETWORKS[n]] for n in a.names}
    waiting, failed, change = [n for n in a.names if not finished(n)], [], threading.Condition()
    missing = {p for n in waiting for p in parents[n] if p not in waiting and not finished(p)}
    if missing:
        sys.exit(f"train these first: {' '.join(sorted(missing))}")
    if a.dry:
        return print(*(" ".join(["python", *command(n)]) for n in waiting), sep="\n")
    os.makedirs(f"{WORK}/logs", exist_ok=True)

    def ready():
        return [n for n in waiting if all(map(finished, parents[n]))]

    def work(gpu):
        while True:
            with change:
                change.wait_for(lambda: failed or not waiting or ready())
                if failed or not waiting:
                    return
                name = ready()[0]
                waiting.remove(name)
            print(f"GPU {gpu}: {name}", flush=True)
            with open(f"{WORK}/logs/{name}.log", "a") as log:
                code = subprocess.call([sys.executable, *command(name)], stdout=log, stderr=log, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
            with change:
                if code or not finished(name):
                    failed.append(name)
                change.notify_all()

    threads = [threading.Thread(target=work, args=(gpu,)) for gpu in os.environ.get("GPUS", "0").split()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit(f"failed: {' '.join(failed)}, see {WORK}/logs")


if __name__ == "__main__":
    main()
