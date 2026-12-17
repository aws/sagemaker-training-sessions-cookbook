# Third-Party Notices

## Code

### IFEval instruction checkers (Google Research)

`training_sessions_cookbook/rl/envs/ifeval_checks.py` is adapted from the
IFEval reference implementation, `instruction_following_eval/` in
https://github.com/google-research/google-research (files `instructions.py`,
`instructions_util.py`, `instructions_registry.py`, `evaluation_lib.py`, at
commit e6890f8). The modifications are listed in the module docstring.

    Copyright 2026 The Google Research Authors.

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

The upstream repository ships no NOTICE file. The full Apache License 2.0
text is in this repository's [`LICENSE`](LICENSE).

## Datasets (downloaded at run time, not redistributed)

| Dataset | License | Used by |
|---|---|---|
| [google/IFEval](https://huggingface.co/datasets/google/IFEval) | Apache-2.0 | IFEval evaluation (`--ifeval_val`, `tools/eval_ifeval.py`) |
| [allenai/IF_multi_constraints_upto5](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) | ODC-BY-1.0 | `ifeval` env training prompts |
| [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | CC-BY-4.0 | `recipes/recover_if` domain SFT (`tools/prepare_code_sft.py`) |
