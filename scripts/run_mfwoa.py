"""Runner to execute MFWOA hyperparameter search for UNet.

Usage: python -m scripts.run_mfwoa
"""
from src.optim.mfwoa import MFWOA
from src.optim.search_spaces import UNET_SPACE
from src.train.objective import objective_fn

def main():
    opt = MFWOA(UNET_SPACE, objective_fn, pop_size=6, max_iter=6, seed=123)
    best_params, best_score = opt.optimize()
    print("Best params:", best_params)
    print("Best objective (1-dice):", best_score)

if __name__ == '__main__':
    main()
