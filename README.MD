# TensorInfo

**Like MediaInfo, but for `.safetensors` files.**

![](https://github.com/firecat94/TensorInfo/blob/0d6b3368ff0404318daeac2f79934c1552a7feea/screenshot.png)

A WIP Python-based tool to inspect tensor headers, data types, parameter counts, and embedded metadata to try to give you a clear, at-a-glance report of what a model says it is, and what its weights actually look like.

---

## Features

- **Architecture Detection** - Automatically infers model architecture from internal tensor naming patterns:
  - Checkpoints
  - Diffusion backbones
  - VAEs and standalone autoencoders
  - Text encoders
  - LLMs
  - Upscalers 
  - Adapters & LoRAs
  - Vision utilities

- **Category Breakdown** - See tensors grouped by component with byte/param counts and percentages

- **Precision Analysis** - Full dtype breakdown (F32, BF16, F16, F8 variants, INT8, etc.)

- **Metadata Viewer** - Parses and pretty-prints embedded `__metadata__` fields

- **Windows Integration** -
  - Right-click `.safetensors` files to inspect directly
  - Optional AppData installation with Start Menu shortcut
  - Dark/light mode detection with proper titlebar theming

- **Customizable Display** -
  - Fixed-width font selection
  - Word wrap toggle
  - Scrollbar visibility
  - Show/hide full tensor list

---

## Installation

### Option 1: Run Directly
Can be double-clicked in Windows to run in-place and used directly, or ran from a console pointing to a `.safetensors` file to inspect it.
```
python TensorInfo.py path/to/model.safetensors
```

### Option 2: Install to AppData (Windows)
Use the Settings dialog to install for persistent access and shell integration.

Then just right-click any `.safetensors` file → **Inspect with TensorInfo**

---

## Requirements

- Python 3.8+
- tkinter (included with most Python installations)

No additional dependencies required!

---

## Acknowledgments

Inspired by [MediaInfo](https://mediaarea.net/en/MediaInfo) by **Atak_Snajpera** and **Zenitram**.

Tensor categorization heuristics were developed through testing against a wide variety of safetensors files. If you encounter a model that's miscategorized or unrecognizable, feel free to report it with a link to the problematic safetensors file and I'll have a look when I get a chance. If you're a developer, feel free to submit pull requests.