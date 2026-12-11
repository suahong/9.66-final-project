"""Hierarchical Bayesian models for the bag-and-object experiment.

Modules
-------
trials      : which conditions to predict (reuses run_llm.load_trials)
grids       : hypothesis grids over alpha and beta, plus their priors
likelihood  : Dirichlet-multinomial math shared by every model
basic_model : Kemp, Perfors & Tenenbaum (2007) model (one alpha, one beta)
"""
