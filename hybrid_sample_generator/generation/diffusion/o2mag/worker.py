"""O2MAG worker for ``O2MAGGenerator``; runs with O2MAG's own Python 3.10.

Started as ``python worker.py --o2mag-dir <O2MAG checkout> --model-path <SD 1.5>
--num-inference-steps 50 --tuning-steps 500 --tuning-seed 0 --learning-rate
0.003``. It loads Stable Diffusion once and then follows the protocol of
``hybrid_sample_generator.generation.external_process``:

    {"command": "generate", "request": "<in.npz>", "answer": "<out.npz>",
     "prompts": [background, reference, output], "negative_prompt": "...",
     "boost_word": "defect", "embedding": "<cache file>.pt"}
    {"command": "quit"}

``in.npz`` holds ref_image and tar_image ((H,W,3) uint8 RGB) and ref_mask and
tar_mask ((H,W) 0/1). ``out.npz`` gets ``image`` ((H,W,3) float32, 0-255): the
background with the new defect, at the size of the inputs. The reply names
where the tuned embedding came from: "cache", "tuned" or "none" (no tuning).

The steps follow ``run_one_task`` in O2MAG's ``edit_anomaly_moregpu_fewshot.py``
with O2MAG's own building blocks and fixed values. Differences: the arrays come
from the request instead of image files (resized to 512 px the same way), the
prompts are the request's, the background and reference branches get the
prompt of their own image (order of O2MAG's visualization_attention_map.py),
the attention-control step windows are counted over num_inference_steps, the
prompt tuning is seeded, and the pipeline is loaded once for all requests.

Keep this file Python 3.10 compatible and free of hybrid_sample_generator imports.
"""
import argparse
import json
import os
import sys
import traceback

REPLY_PREFIX = "[worker] "  # same as external_process.REPLY_PREFIX

# Fixed values of the original code.
GUIDANCE_SCALE = 7.5
WORD_BOOST = 100
SELF_REPLACE_STEPS = 0.1
CROSS_REPLACE_STEPS = (0.4, 0.8)
START_STEP = 4
START_LAYER = 9
END_LAYER = 16
SIZE = 512


def reply(**fields):
    sys.stdout.write(REPLY_PREFIX + json.dumps(fields) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--o2mag-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--num-inference-steps", type=int, required=True)
    parser.add_argument("--tuning-steps", type=int, required=True)
    parser.add_argument("--tuning-seed", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    args = parser.parse_args()

    os.chdir(args.o2mag_dir)
    sys.path.insert(0, args.o2mag_dir)
    import torch

    worker = Worker(args)
    reply(
        status="ready",
        num_inference_steps=args.num_inference_steps,
        tuning_steps=args.tuning_steps,
        tuning_seed=args.tuning_seed,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("command") == "quit":
            return
        try:
            source = worker.handle(request)
            reply(status="ok", embedding_source=source)
        except Exception as exc:  # report and keep serving
            traceback.print_exc(file=sys.stdout)
            reply(status="error", message="{}: {}".format(type(exc).__name__, exc))


class Worker:
    """Stable Diffusion with O2MAG's attention control, loaded once."""

    def __init__(self, args):
        import torch
        from diffusers import DDIMScheduler
        from triag.diffuser_utils import McaPipeline_Replace

        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
        )
        self.pipe = McaPipeline_Replace.from_pretrained(
            args.model_path, scheduler=scheduler
        ).to(self.device)
        # As in the original: avoid a white cast from a half-precision VAE.
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.enable_vae_slicing()

    def handle(self, request):
        import numpy as np
        import torch

        with np.load(request["request"]) as data:
            ref_image = data["ref_image"]
            ref_mask = data["ref_mask"]
            tar_image = data["tar_image"]
            tar_mask = data["tar_mask"]
        prompts = list(request["prompts"])
        embedding, source = self.embedding(
            request["embedding"], ref_image, prompts[2], request["negative_prompt"]
        )
        image = self.generate(
            ref_image, ref_mask, tar_image, tar_mask, prompts,
            request["negative_prompt"], request["boost_word"], embedding,
        )
        np.savez(request["answer"], image=image)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return source

    def embedding(self, path, ref_image, prompt, negative_prompt):
        """The output prompt's embedding tuned on the reference, from the cache or tuned now."""
        import torch

        if self.args.tuning_steps == 0:
            return None, "none"
        if os.path.exists(path):
            embedding = torch.load(path, map_location="cpu")["embed"]
            return embedding.to(self.device, dtype=self.pipe.unet.dtype), "cache"
        embedding = self.tune(ref_image, prompt, negative_prompt)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        partial = path + ".part"
        torch.save({"embed": embedding.cpu()}, partial)
        os.replace(partial, path)
        return embedding.to(self.device, dtype=self.pipe.unet.dtype), "tuned"

    def tune(self, ref_image, prompt, negative_prompt):
        """O2MAG's anomaly-guided prompt optimization (500 Adam steps in the original)."""
        import numpy as np
        import torch
        from PIL import Image
        from torch.optim import Adam
        from triag.prompt_optimize import StableDiffusion

        # O2MAG's seed_everything would also change cuDNN settings for the generation.
        torch.manual_seed(self.args.tuning_seed)
        torch.cuda.manual_seed_all(self.args.tuning_seed)
        model = StableDiffusion(device=self.device, fp16=False, model_path=self.args.model_path)
        model.get_text_embeds([prompt], [negative_prompt])
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.embeddings["pos"].requires_grad_(True)
        optimizer = Adam([model.embeddings["pos"]], lr=self.args.learning_rate)
        # As the original loads the reference: PIL resize to 512, then 0-1 in fp16.
        image = np.asarray(Image.fromarray(ref_image).resize((SIZE, SIZE)))
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).to(torch.float16) / 255.0
        image = image.to(self.device).unsqueeze(0)
        for _ in range(self.args.tuning_steps):
            optimizer.zero_grad()
            loss = model.train_step(image.clone().detach())
            loss.backward(retain_graph=True)
            optimizer.step()
        embedding = model.get_embedding()
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return embedding

    def generate(self, ref_image, ref_mask, tar_image, tar_mask, prompts,
                 negative_prompt, boost_word, embedding):
        """Invert both images and denoise the three branches with attention control."""
        import torch
        import torch.nn.functional as F
        from triag.diffuser_utils import LocalBlend
        from triag.mca_p2p import McaControlReplace
        from triag.mca_utils import regiter_attention_editor_diffusers
        from triag.ptp_utils import get_equalizer

        steps = self.args.num_inference_steps
        reference = self.image_tensor(ref_image)
        background = self.image_tensor(tar_image)
        mask_ref = self.mask_tensor(ref_mask)
        mask_tar = self.mask_tensor(tar_mask)

        # The inversion runs with plain attention, as in a freshly loaded pipeline.
        plain_attention(self.pipe)
        _, ref_latents = self.pipe.invert(
            reference, "", guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=steps, return_intermediates=True,
        )
        start, background_latents = self.pipe.invert(
            background, "", guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=steps, return_intermediates=True,
        )

        equalizer = get_equalizer(
            prompts[2], (boost_word,), (WORD_BOOST,), self.pipe.tokenizer
        ).to(self.device)
        editor = McaControlReplace(
            prompts, self.pipe.tokenizer, [0, 1, 2, 3],
            self_replace_steps=SELF_REPLACE_STEPS,
            cross_replace_steps=CROSS_REPLACE_STEPS,
            equalizer=equalizer,
            start_step=START_STEP, end_step=steps,
            start_layer=START_LAYER, end_layer=END_LAYER,
            total_steps=steps,
            mask_s=mask_ref, mask_t=mask_tar,
        )
        regiter_attention_editor_diffusers(self.pipe, editor)
        output = self.pipe(
            prompts,
            latents=start.expand(len(prompts), -1, -1, -1),
            num_inference_steps=steps,
            guidance_scale=GUIDANCE_SCALE,
            ref_intermediate_latents=[ref_latents, background_latents],
            lbl=LocalBlend(mask_tar),
            neg_prompt=negative_prompt,
            mask_r=mask_ref,
            mask_t=mask_tar,
            opt_embeddings=embedding,
            output_type="pt",
        )
        # The output branch, 0-1, back to the size of the inputs.
        result = F.interpolate(output[-1:].float(), size=ref_image.shape[:2], mode="area")[0]
        return (result.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype("float32")

    def image_tensor(self, rgb):
        """(H,W,3) uint8 to (1,3,512,512) in [-1,1], as O2MAG's load_image_512."""
        import torch
        import torch.nn.functional as F

        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        image = F.interpolate(image, (SIZE, SIZE), mode="bilinear", align_corners=False)
        return image.to(self.device)

    def mask_tensor(self, mask):
        """(H,W) 0/1 to a (512,512) 0/1 float mask, as O2MAG's load_mask_binary."""
        import numpy as np
        import torch
        from PIL import Image

        image = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(
            (SIZE, SIZE), Image.NEAREST
        )
        plane = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
        return (plane > 0.5).float().to(self.device)


def plain_attention(pipe):
    """Undo regiter_attention_editor_diffusers: it replaces ``forward`` per module."""
    for module in pipe.unet.modules():
        module.__dict__.pop("forward", None)


if __name__ == "__main__":
    main()
