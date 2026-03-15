import argparse
from train.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--num_res_blocks', type=int, default=6)
    parser.add_argument('--channels', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--n_epochs', type=int, default=4)
    parser.add_argument('--n_self_play_games', type=int, default=20)
    parser.add_argument('--n_eval_games', type=int, default=20)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--entropy_coef', type=float, default=0.02)
    parser.add_argument('--value_coef', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--curriculum_threshold', type=float, default=0.7)
    parser.add_argument('--curriculum_nr_threshold', type=float, default=0.3)
    parser.add_argument('--curriculum_patience', type=int, default=10)
    parser.add_argument('--eval_gif_interval', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def main():
    args = parse_args()
    config = vars(args)
    trainer = Trainer(config)
    trainer.train(n_iterations=args.iterations)


if __name__ == '__main__':
    main()
