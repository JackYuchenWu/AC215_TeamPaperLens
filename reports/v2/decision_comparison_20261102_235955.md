# Decision model comparison (20261102_235955)

20 synthetic menus x 10 dishes; 197 samples scored; 3 true dishes lost by stage 1 (qwen3.5-4b, prompt 2.1). Chance top-1 = 0.10.

| decider | top-1 | top-3 | MRR | latency s |
|---|---|---|---|---|
| siglip siglip-so400m-patch14-384 [name] | 0.838 | 0.934 | 0.894 | 2.58 |
| siglip siglip-so400m-patch14-384 [name+desc] | 0.838 | 0.944 | 0.898 |  |
| siglip siglip-so400m-patch14-384 [oracle names] | 0.838 | 0.939 | 0.895 |  |
