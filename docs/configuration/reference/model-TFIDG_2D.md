# TFIDG_2D

Select with `config.model.set_model('TFIDG_2D')`. The table shows the actual defaults for this model variant. A dash in Default search means the parameter stays fixed unless you assign a compatible distribution through `config.model.search`.

| Parameter | Type | Default | Allowed values | Meaning | Default search |
| --- | --- | --- | --- | --- | --- |
| `config.model.parameters.guidance_scale` | `float` | `4.5` | `> 0.0` | Classifier-free guidance scale (paper: 4.5, original code: 3.5). | — |
| `config.model.parameters.guidance_eta` | `float` | `0.02` | `>= 0.0` | Strength of the energy guidance that pulls the new defect towards the real one (paper: 0.04, original code: 0.08). Larger values make defects darker and less stable. | — |
| `config.model.parameters.guidance_steps` | `int` | `30` | `[0, 50]` | Number of the 50 sampling steps with energy guidance (Tn). | — |
| `config.model.parameters.output_dir` | `str \| None` | `None` | — | Folder for TF-IDG's own inputs and full-size output as PNG images, one subfolder per call; None saves nothing. | — |
