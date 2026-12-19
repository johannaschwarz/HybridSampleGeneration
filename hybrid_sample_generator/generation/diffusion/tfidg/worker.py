"""TF-IDG worker for ``TFIDGGenerator``; runs with TF-IDG's own Python 3.8.

Started as ``python worker.py --tfidg-dir <TF-IDG checkout> --guidance-scale ...
--guidance-eta ... --guidance-steps ...``; the TF-IDG fork that setup.sh
installs turns the original fixed values into the attributes set here.
Importing TF-IDG's
``run_inference`` loads the model; then the worker follows the protocol of
``hybrid_sample_generator.generation.external_process``:

    {"command": "generate", "request": "<in.npz>", "answer": "<out.npz>", "seed": 7}
    {"command": "quit"}

``in.npz`` holds ref_image and tar_image ((H,W,3) uint8 RGB) and ref_mask and
tar_mask ((H,W) 0/1). ``out.npz`` gets ``image`` ((H,W,3) float32, 0-255): the
target image with the new defect.

The original code draws a random seed and never seeds the noise, so Python,
NumPy and Torch are seeded before every request. The estimator network it
builds on import is random as well and gets a fixed seed.

Keep this file Python 3.8 compatible and free of hybrid_sample_generator imports.
"""
import argparse
import json
import os
import random
import sys
import traceback

REPLY_PREFIX = "[worker] "  # same as external_process.REPLY_PREFIX
ESTIMATOR_SEED = 0


def reply(**fields):
    sys.stdout.write(REPLY_PREFIX + json.dumps(fields) + "\n")
    sys.stdout.flush()


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tfidg-dir", required=True)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--guidance-eta", type=float, required=True)
    parser.add_argument("--guidance-steps", type=int, required=True)
    args = parser.parse_args()

    # TF-IDG reads configs/ and checkpoint/ relative to its checkout.
    os.chdir(args.tfidg_dir)
    sys.path.insert(0, args.tfidg_dir)
    import numpy as np
    import torch

    seed_everything(ESTIMATOR_SEED)
    import run_inference

    run_inference.guidance_scale = args.guidance_scale
    run_inference.ddim_sampler.guidance_eta = args.guidance_eta
    run_inference.ddim_sampler.guidance_steps = args.guidance_steps
    reply(
        status="ready",
        guidance_scale=run_inference.guidance_scale,
        guidance_eta=run_inference.ddim_sampler.guidance_eta,
        guidance_steps=run_inference.ddim_sampler.guidance_steps,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("command") == "quit":
            return
        try:
            with np.load(request["request"]) as data:
                seed_everything(int(request["seed"]))
                image, _item = run_inference.inference_single_image(
                    data["ref_image"],
                    data["ref_mask"].astype(np.uint8),
                    data["tar_image"].copy(),
                    data["tar_mask"].astype(np.uint8),
                )
            np.savez(request["answer"], image=np.asarray(image, dtype=np.float32))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            reply(status="ok")
        except Exception as exc:  # report and keep serving
            traceback.print_exc(file=sys.stdout)
            reply(status="error", message="{}: {}".format(type(exc).__name__, exc))


if __name__ == "__main__":
    main()
