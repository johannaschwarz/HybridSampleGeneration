# O2MAG_2D

Select with `config.model.set_model('O2MAG_2D')`. The table shows the actual defaults for this model variant.

| Parameter | Type | Default | Allowed values | Meaning |
| --- | --- | --- | --- | --- |
| `config.model.parameters.object_name` | `str` | `'object'` | — | Name of the inspected object in the prompts, for example 'wall plug': 'a photo of a defect on a <object_name>'. |
| `config.model.parameters.num_inference_steps` | `int` | `50` | `>= 1` | Denoising steps of Stable Diffusion (paper and original code: 50). |
| `config.model.parameters.tuning_steps` | `int` | `500` | `>= 0` | Steps of the prompt-embedding tuning on the real anomaly (paper and original code: 500); 0 uses the plain prompt. |
| `config.model.parameters.tuning_seed` | `int` | `0` | `>= 0` | Seed of the prompt-embedding tuning; fixed so that the tuned embedding of a real anomaly is reused from the cache. |
| `config.model.parameters.output_dir` | `str \| None` | `None` | — | Folder for O2MAG's own inputs and output as PNG images, one subfolder per call; None saves nothing. |
