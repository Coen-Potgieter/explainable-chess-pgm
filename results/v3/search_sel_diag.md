# Which moves does candidate selection miss at depth 2? (diagnostic, §3.10)

400 (validation position, random root move) pairs, 12,958 replies, every follow-up searched; frozen evaluator; softmin τ per band from the d2full mixture. k = 6.

## Our follow-ups (hard max)

- Best follow-up is forcing: 52.1%; quiet: 47.9% (mean 29.1 quiet moves available).
- Quiet best move in the top 6 by habit: 18.2%; by policy: 74.1%; by static value: 83.1%.
- Median rank of the quiet best move: habit 17, policy 2, static value 0.
- Value lost per reply when keeping forcing + top 6 quiet (evaluator units, mean / share > 0.05): habit 0.457 / 37.8%; policy 0.167 / 11.6%; value 0.143 / 7.9%.

## The opponent's replies (softmin)

- Replies per root move: 32.4, quiet 29.5.
- Softmin weight on forcing replies: 39.5%. With the top 6 quiet replies added, by habit: 53.5%; by policy: 61.9%; by lowest depth-1 value: 70.5%.
- Depth 2 minus depth 1 per reply: mean 0.654 (within-move sd 0.728); correlation of depth-1 with depth-2 values within a root move: 0.932.

