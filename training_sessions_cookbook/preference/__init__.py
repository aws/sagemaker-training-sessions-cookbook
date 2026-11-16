"""Preference-alignment training loops over SageMaker Training Sessions.

Peer of :mod:`training_sessions_cookbook.sft` and
:mod:`training_sessions_cookbook.rl`. Two objectives live here:

**KTO** (Kahneman-Tversky Optimization) aligns a model from a **binary**
desirable/undesirable signal - no paired preferences required - and is trained
through the stock ``forward`` / ``forward_backward`` service API via the
surrogate-gradient trick, with no custom server-side loss kernel.

* :mod:`.kto` - the pure KTO arithmetic (loss, per-sequence gradient, KL point).
* :mod:`.data` - preference-dataset loading, rendering, and datum shaping.
* :mod:`.train` - the training loop (``python -m
  training_sessions_cookbook.preference.train``).

**DPO** (Direct Preference Optimization) aligns a model from **paired**
chosen/rejected replies. The service computes the loss (``loss_fn=
"dpo_sigmoid"``); the client packs each pair into one datum and supplies the
reference log-probs, which the trainer scores before its first update.

* :mod:`.dpo` - packing, drop rules, reference splitting, config and checks.
* :mod:`.dpo_data` - pair loading, rendering (the qwen3 layout of
  :mod:`.data`) and batching.
* :mod:`.dpo_train` - the training loop (``python -m
  training_sessions_cookbook.preference.dpo_train``).
"""
