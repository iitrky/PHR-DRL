"""Mapping between the method names used in the paper and the names used in the code.

During development several methods were renamed; the trained-model files and result keys
kept their original names so that every released result can be traced to the run that
produced it. Use this table (also in README.md) to translate.
"""

# paper name -> model-file tag in models/  (models/<tag>_s<seed>.pkl, seeds 0, 1, 2)
TAG = {
    "PHR-DRL-C": "DQN-tuned_CHO",                      # proposed: learned per-user CHO config, measurement-driven
    "PHR-DRL-C-F": "PHR-DRL-C2",                       # same agent driven by the 0.5 s anchored forecast
    "PHR-DRL-C w/o ping-pong control": "PHR-DRL-C",    # earlier 8-action version (Table 11)
    "PHR-DRL": "UAP-DRL",                              # end-to-end agent (stay / HO / reserve commands)
    "PHR-DRL (learned forecaster)": "PHR-DRL_(learned_forecaster)",
    "PHR-DRL (interruption-weighted)": "PHR-DRL_(low_interruption)",
    "Reactive-DDQN": "Reactive-DDQN",
    # ablations of PHR-DRL (Table 6)
    "PHR-DRL w/o prediction": "wo_prediction",
    "PHR-DRL w/o reservation": "wo_reservation",
    "PHR-DRL w/o uncertainty": "wo_uncertainty",
    "PHR-DRL w/o Lagrangian": "wo_Lagrangian",
    "PHR-DRL w/o anchoring": "wo_anchoring",
    # ablations of PHR-DRL-C-F (Table 12)
    "PHR-DRL-C-F w/o return margin": "C2_wo_return_margin",
    "PHR-DRL-C-F w/o ping-pong multiplier": "C2_wo_PP_multiplier",
    "PHR-DRL-C-F w/o reservation": "C2_wo_reservation",
}

# paper name -> variant key passed to train_all.py (see DRL_VARIANTS in run.py)
VARIANT = {
    "PHR-DRL-C": "DQN-tuned CHO",
    "PHR-DRL-C-F": "PHR-DRL-C2",
    "PHR-DRL-C w/o ping-pong control": "PHR-DRL-C",
    "PHR-DRL": "UAP-DRL",
    "PHR-DRL (learned forecaster)": "PHR-DRL (learned forecaster)",
    "PHR-DRL (interruption-weighted)": "PHR-DRL (low interruption)",
    "Reactive-DDQN": "Reactive-DDQN",
    "PHR-DRL w/o prediction": "w/o prediction",
    "PHR-DRL w/o reservation": "w/o reservation",
    "PHR-DRL w/o uncertainty": "w/o uncertainty",
    "PHR-DRL w/o Lagrangian": "w/o Lagrangian",
    "PHR-DRL w/o anchoring": "w/o anchoring",
    "PHR-DRL-C-F w/o return margin": "C2 w/o return margin",
    "PHR-DRL-C-F w/o ping-pong multiplier": "C2 w/o PP multiplier",
    "PHR-DRL-C-F w/o reservation": "C2 w/o reservation",
}

# paper name -> key in results/main.json
MAIN_KEY = {
    "PHR-DRL-C": "DQN-tuned CHO",
    "PHR-DRL-C-F": "PHR-DRL-C2",
    "PHR-DRL-C w/o ping-pong control": "PHR-DRL-C",
    "PHR-DRL": "UAP-DRL",
    "PHR-DRL (learned forecaster)": "PHR-DRL-learned",
    "PHR-DRL (interruption-weighted)": "PHR-DRL-lowint",
    "Reactive-DDQN": "Reactive-DDQN",
    "A3": "A3", "A3-MRO": "A3-MRO", "CHO": "CHO", "Pred-CHO": "Pred-CHO",
}
